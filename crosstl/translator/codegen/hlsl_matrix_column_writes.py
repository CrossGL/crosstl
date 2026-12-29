"""Writes through a dynamic CrossGL matrix column in HLSL output.

CrossGL ``m[k]`` is column ``k`` while HLSL's ``m[k]`` is row ``k`` (see :mod:`.hlsl_matrix_orientation`), so a
dynamic column read is ``transpose(m)[k]``. That is not an lvalue, but DXC accepts an assignment, an increment and
an ``out`` or ``inout`` argument through it: checked with DXC 1.9.2602, ``transpose(m)[k].y = 7.0``,
``transpose(m)[k].y++`` and ``bump(transpose(m)[k])`` all compile to DXIL that writes a temporary nothing reads,
so the source's write is lost without a diagnostic. This module routes each such write through the matrix:

* ``m[k] op= v`` and ``m[k].yx op= v`` whose value is discarded store each element they write in place, since
  HLSL ``m[r][k]`` is CrossGL ``m[k][r]`` and is an lvalue. A value that more than one element store reads is
  evaluated once, first, into a function-scope temporary::

      (__crossgl_column = (v), m[1][k] op= __crossgl_column[0], m[0][k] op= __crossgl_column[1])

  The whole column assigned in a statement of its own keeps the column setter,
  ``m = __crossgl_set_column_float2x2(m, k, v)``. No operand of a comma expression has a matrix type, which
  DXC's SPIR-V back end cannot compile.
* ``m[k]++`` and ``m[k].y--`` whose value is discarded are the compound assignments ``+= 1`` and ``-= 1``. So are
  they for a constant column, ``m._m01_m11 += 1.0``, where DXC's SPIR-V back end fails on ``++``.
* An ``out`` or ``inout`` argument ``m[k]`` or ``m[k].y``, and the result argument of a built-in such as
  ``modf`` or ``frexp``, is passed through a temporary whose elements are stored back after the call
  (:mod:`.hlsl_call_argument_order`).

A matrix in a GLSL buffer block is held as bytes, and the generator's assignment lowering stores its columns; its
increments and reference arguments take the same routes, through that lowering. The column index is evaluated once: an index with a side effect goes into a temporary first. Any other write
through a dynamic column, such as an assignment or increment whose value is used, is refused.
"""

from __future__ import annotations

import copy
import re

from ..ast import (
    ArrayAccessNode,
    AssignmentNode,
    IdentifierNode,
    LiteralNode,
    MemberAccessNode,
    PrimitiveType,
    SwizzleNode,
)
from .glsl_buffer_block_arrays import glsl_buffer_matrix_column_access

__all__ = [
    "column_copy_back",
    "constant_column_components",
    "dynamic_matrix_column",
    "hlsl_column_increment",
    "hlsl_column_write",
    "hlsl_swizzle_increment",
    "hlsl_native_compound_assignment",
    "slang_column_increment",
]

_SWIZZLE_SETS = ("xyzw", "rgba", "stpq")
# CrossGL matrices hold floating-point values (GLSL 4.60 section 4.1.6), so these are their compound operators.
_COMPONENTWISE = frozenset({"=", "+=", "-=", "*=", "/="})
_SWIZZLE = re.compile(r"[xyzw]{1,4}|[rgba]{1,4}|[stpq]{1,4}")


def _array(node):
    return getattr(node, "array_expr", getattr(node, "array", None))


def _index(node):
    return getattr(node, "index_expr", getattr(node, "index", None))


def _swizzle_indices(components):
    """The component indices a swizzle selects, or ``None`` when it is not a swizzle."""
    if not isinstance(components, str) or not _SWIZZLE.fullmatch(components):
        return None
    letters = next(group for group in _SWIZZLE_SETS if components[0] in group)
    return tuple(letters.index(letter) for letter in components)


def _swizzle_of(expr):
    """``(vector_expr, indices)`` when ``expr`` is a swizzle, else ``None``."""
    if isinstance(expr, SwizzleNode):
        indices = _swizzle_indices(expr.components)
        return None if indices is None else (expr.vector_expr, indices)
    if isinstance(expr, MemberAccessNode):
        indices = _swizzle_indices(getattr(expr, "member", None))
        if indices is None:
            return None
        return getattr(expr, "object_expr", getattr(expr, "object", None)), indices
    return None


def _matrix_column(generator, expr):
    """``(column, indices)`` when ``expr`` names a column of a matrix, or components of one, else ``None``.

    ``column`` is the ``m[k]`` node and ``indices`` the column components a swizzle chain selects, or ``None``
    for the whole column.
    """
    indices = None
    node = expr
    while True:
        swizzle = _swizzle_of(node)
        if swizzle is None:
            break
        node, inner = swizzle
        if indices is not None and any(index >= len(inner) for index in indices):
            # A struct member spelled like a swizzle (``s.b.zx``): a matrix column is a vector, so every link of
            # a chain that ends at one is a swizzle that selects among the components of the link inside it.
            return None
        # An outer swizzle selects among the components the inner one selected.
        indices = inner if indices is None else tuple(inner[i] for i in indices)
    if not isinstance(node, ArrayAccessNode):
        return None
    if generator.hlsl_matrix_orientation.expression_dimensions(_array(node)) is None:
        return None
    return node, indices


def dynamic_matrix_column(generator, expr, *, buffers=False):
    """What :func:`_matrix_column` returns when ``expr`` names a dynamic column of a matrix HLSL holds, else ``None``.

    A matrix in a GLSL buffer block is held as bytes and has its own store path, so its columns count only with
    ``buffers``.
    """
    parsed = _matrix_column(generator, expr)
    if parsed is None:
        return None
    node = parsed[0]
    if generator.hlsl_matrix_orientation.constant_index(_index(node)) is not None:
        return None
    if not buffers and glsl_buffer_matrix_column_access(generator, node) is not None:
        return None
    return parsed


def constant_column_components(generator, expr):
    """HLSL for ``m[2].x`` or ``m[2].zx`` of a constant column, else ``None``.

    The components are named on the matrix, ``m[0][2]`` and ``m._m22_m02``. DXC writes invalid SPIR-V for a store to
    a swizzle of a matrix swizzle, ``m._m02_m12_m22.x = v``.
    """
    parsed = _matrix_column(generator, expr)
    if parsed is None or parsed[1] is None:
        return None
    (column, indices), orientation = parsed, generator.hlsl_matrix_orientation
    constant = orientation.constant_index(_index(column))
    _scalar, rows, columns = orientation.expression_dimensions(_array(column))
    if constant is None or not 0 <= constant < columns or max(indices) >= rows:
        return None
    if len(indices) == 1:
        row = LiteralNode(indices[0], PrimitiveType("int"))
        return orientation.element(_array(column), _index(column), row)
    base = orientation.operand(_array(column))
    return base + "." + "".join(f"_m{row}{constant}" for row in indices)


def _temporary(generator, type_name, stem):
    """Declare a function-scope temporary of HLSL type ``type_name``; its name, or ``None``. Slang output has none."""
    declarations = getattr(generator, "hlsl_wide_integer_compound_indices", None)
    if declarations is None or not type_name:
        return None
    used = generator.current_identifier_reserved_names | set(
        generator.local_variable_types
    )
    used.update(generator.hlsl_wide_integer_reserved_names)
    used.update(generator.global_variable_types)
    used.update(name for _type, name in declarations)
    name = stem
    while name in used or name in generator.HLSL_RESERVED_LOCAL_IDENTIFIER_NAMES:
        name += "_"
    generator.current_identifier_reserved_names.add(name)
    generator.local_variable_types[name] = type_name
    declarations.append((type_name, name))
    return name


def _refuse(generator, detail):
    return generator.refuse_lowering(
        f"DirectX writes a dynamic matrix column through a copy of the matrix, and {detail}"
    )


def hlsl_column_write(generator, target, value, op, *, discarded, standalone=True):
    """HLSL for ``target op= value`` when ``target`` writes through a dynamic matrix column, else ``None``.

    The result is an expression whose value is meaningless, so it is only valid where the value is
    ``discarded``; anywhere else the write is refused. A ``standalone`` write is a whole statement, not an
    operand of a comma expression.
    """
    parsed = dynamic_matrix_column(generator, target)
    if parsed is None:
        return None
    if not discarded:
        return _refuse(generator, "the assignment's value is used")
    column, indices = parsed
    orientation = generator.hlsl_matrix_orientation
    matrix_expr = _array(column)
    index_expr = _index(column)
    repeatable = generator.hlsl_expression_is_repeatable
    if not repeatable(matrix_expr):
        return _refuse(generator, "the matrix expression has a side effect")
    if op not in _COMPONENTWISE:
        return _refuse(generator, f"'{op}' has no componentwise column lowering")
    if op == "*=" and orientation.expression_dimensions(value) is not None:
        return _refuse(
            generator,
            "a column-times-matrix compound assignment has no column lowering",
        )
    scalar, rows, columns = orientation.expression_dimensions(matrix_expr)
    if indices is None:
        indices = tuple(range(rows))
    elif any(component >= rows for component in indices) or len(set(indices)) != len(
        indices
    ):
        return _refuse(
            generator, "the swizzle does not name distinct column components"
        )
    steps = []
    rendered_value = generator.generate_expression(value)
    index = generator.generate_expression(index_expr)
    base = generator.generate_expression(matrix_expr)
    whole = indices == tuple(range(rows))
    if standalone and op == "=" and whole and repeatable(index_expr):
        # The whole column in one statement: the setter returns the updated matrix.
        setter = orientation.column_setter(scalar, rows, columns)
        return f"{base} = {setter}({base}, {index}, {rendered_value})"
    if not repeatable(index_expr):
        name = _temporary(generator, "int", "__crossgl_column_index")
        if name is None:
            return _refuse(generator, "the column index has a side effect")
        steps.append(f"{name} = {index}")
        index = name
    if len(indices) == 1:
        components = [f"({rendered_value})"]
    elif isinstance(value, IdentifierNode) and generator.expression_component_count(
        value
    ) == len(indices):
        components = [f"{rendered_value}[{j}]" for j in range(len(indices))]
    elif not hasattr(generator, "hlsl_wide_integer_compound_indices"):
        # The Slang generator declares no temporaries, so a function takes the value once and stores it.
        elements = ", ".join(f"{base}[{row}][{index}]" for row in indices)
        vector = f"{scalar}{len(indices)}"
        if op != "=":
            rendered_value = f"{vector}({elements}) {op[0]} ({rendered_value})"
        store = orientation.component_store(scalar, len(indices))
        return f"{store}({elements}, {rendered_value})"
    else:
        # Every element store reads the value, so it is evaluated once, first.
        name = _temporary(generator, f"{scalar}{len(indices)}", "__crossgl_column")
        if name is None:
            return _refuse(generator, "the column has no function-scope temporary")
        steps.append(f"{name} = {rendered_value}")
        components = [f"{name}[{j}]" for j in range(len(indices))]
    # HLSL m[r][c] is CrossGL m[c][r]; each element store writes the matrix in place, and no comma
    # operand has a matrix type (DXC's SPIR-V back end has no comma operator over matrices).
    for row, component in zip(indices, components):
        steps.append(f"{base}[{row}][{index}] {op} {component}")
    return steps[0] if len(steps) == 1 else "(" + ", ".join(steps) + ")"


def slang_column_increment(generator, expr):
    """``m[k] += 1`` for the Slang statement ``m[k]++`` of a dynamic column, else ``None``."""
    operator = str(getattr(expr, "operator", ""))
    if operator not in {"++", "--"}:
        return None
    if dynamic_matrix_column(generator, expr.operand, buffers=True) is None:
        return None
    one = LiteralNode(1, PrimitiveType("int"))
    return AssignmentNode(expr.operand, one, "+=" if operator == "++" else "-=")


def hlsl_column_increment(generator, expr, operand, operator):
    """HLSL for ``operand++`` or ``operand--`` on a matrix column or on several components of one, else ``None``."""
    discarded = expr is getattr(generator, "hlsl_statement_expression", None)
    if dynamic_matrix_column(generator, operand, buffers=True) is None:
        return _constant_column_increment(generator, expr, operand, operator, discarded)
    if not discarded:
        return _refuse(generator, "the increment's value is used")
    op = "+=" if operator == "++" else "-="
    one = LiteralNode(1, PrimitiveType("int"))
    write = hlsl_column_write(generator, operand, one, op, discarded=True)
    if write is not None:
        return write
    # A buffer block column: the generator's assignment lowering stores its bytes.
    return generator.generate_assignment(
        AssignmentNode(copy.deepcopy(operand), one, op), statement_context=False
    )


def _constant_column_increment(generator, expr, operand, operator, discarded):
    """``m._m01_m11 += 1.0`` for ``m[1]++``: DXC writes invalid SPIR-V for ``++`` on a matrix swizzle."""
    parsed = _matrix_column(generator, operand)
    if parsed is None or glsl_buffer_matrix_column_access(generator, parsed[0]):
        return None
    column, indices = parsed
    orientation = generator.hlsl_matrix_orientation
    scalar, rows, _columns = orientation.expression_dimensions(_array(column))
    count = rows if indices is None else len(indices)
    if count == 1:
        return None
    target = generator.generate_expression(operand)
    return _step(generator, expr, target, scalar, count, operator, discarded)


def _swizzle_update_target(generator, expr, target):
    """Keep the same vector for the load and store in DXC's SPIR-V path."""
    swizzle = _swizzle_of(target)
    if (
        swizzle is None
        or len(swizzle[1]) < 2
        or not generator.hlsl_expression_has_observable_side_effects(target)
        or not generator.is_vector_value_type(
            generator.expression_result_type(swizzle[0])
        )
    ):
        return [], target
    return generator.hlsl_stabilize_inout_lvalue(
        expr,
        target,
        generator.expression_result_type(target),
        operation="swizzle update",
        reason="swizzle-unstable-lvalue",
    )


def hlsl_native_compound_assignment(
    generator, expr, target, value, operator, rhs, *, promoted=None
):
    """Render an HLSL compound operator, including the promoted integer case."""
    prefix, stable = _swizzle_update_target(generator, expr, target)
    lhs = generator.generate_expression(stable)
    if not prefix:
        return f"{lhs} {operator} {rhs}"
    # The right operand can itself read or write the index. Evaluate it before
    # selecting the destination, but inside any conditional or loop update.
    mapped = promoted or generator.map_type(
        generator.expression_result_type(value)
        or generator.expression_result_type(target)
    )
    temp = _temporary(generator, mapped, "__crossgl_swizzle_value")
    return f"({temp} = {rhs}, {', '.join(prefix)}, {lhs} {operator} {temp})"


def hlsl_swizzle_increment(generator, expr, operand, operator):
    """``v.xz += 1`` for ``v.xz++``, or ``None`` for other operands.

    DXC writes invalid SPIR-V for ``++`` on more than one component of a vector.
    """
    swizzle = _swizzle_of(operand)
    if swizzle is None or len(swizzle[1]) == 1:
        return None
    vector_type = generator.expression_result_type(swizzle[0])
    if not generator.is_vector_value_type(vector_type):
        return None
    scalar = generator.vector_component_type(generator.map_type(vector_type))
    if scalar not in {"float", "double", "int", "uint"}:
        return None
    discarded = expr is getattr(generator, "hlsl_statement_expression", None)
    prefix, stable = _swizzle_update_target(generator, expr, operand)
    target = generator.generate_expression(stable)
    step = _step(generator, expr, target, scalar, len(swizzle[1]), operator, discarded)
    return f"({', '.join([*prefix, step])})" if prefix else step


def _step(generator, expr, target, scalar, count, operator, discarded):
    """HLSL that adds or subtracts one from the ``count`` components that ``target`` names."""
    if getattr(expr, "is_postfix", False) and not discarded:
        stepper = generator.hlsl_matrix_orientation.stepper(scalar, count, operator)
        return f"{stepper}({target})"
    one = "1" if scalar in {"int", "uint"} else "1.0"
    write = f"{target} {'+=' if operator == '++' else '-='} {one}"
    return write if discarded else f"({write})"


def column_copy_back(generator, target, name):
    """The copy-back of temporary ``name`` into the dynamic column ``target``, or ``None``."""
    return hlsl_column_write(
        generator, target, IdentifierNode(name), "=", discarded=True, standalone=False
    )
