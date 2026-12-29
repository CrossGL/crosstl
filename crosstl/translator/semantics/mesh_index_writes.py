"""Mesh indices that a program writes one component at a time, written as whole vectors.

Metal stores one vertex index per call, ``mesh.set_index(3 * p + 1, v)``. The CrossGL form of it writes one component of
a primitive's vector, ``indices[(3 * p + 1) / 3u][(3 * p + 1) % 3u] = v``. GL_EXT_mesh_shader, SPIR-V and HLSL allow whole
vectors only. :func:`whole_index_writes` joins the writes that stand side by side and fill one primitive::

    indices[p] = uvec3(a, b, c);

This also covers a loop over the corners of one primitive. Writes that it cannot join, such as those of an invocation
per index, go through an array that the workgroup shares (:mod:`.mesh_output_order`).
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import clone, get_child, is_pure, set_child
from .stage_varyings import literal_int, slots

__all__ = ["IndexWrites", "component_write", "write_of", "written_place"]

_COMPONENTS = {"x": 0, "y": 1, "z": 2, "r": 0, "g": 1, "b": 2}
_LONGEST_LOOP = 12
_UINT = A.PrimitiveType("uint")


def written_place(statement):
    """``(target, value)`` of the plain assignment that ``statement`` is, or ``(None, None)``."""
    if isinstance(statement, A.ExpressionStatementNode):
        statement = statement.expression
    if isinstance(statement, A.AssignmentNode) and statement.operator == "=":
        return statement.target, statement.value
    return None, None


def write_of(statement, name):
    """``(index, value)`` of a statement ``name[index] = value``, or ``None``."""
    target, value = written_place(statement)
    if not isinstance(target, A.ArrayAccessNode) or not _is_name(
        target.array_expr, name
    ):
        return None
    return target.index_expr, value


def component_write(statement, name, width):
    """``(number, value)`` of a statement that writes one component; ``number`` counts all components of ``name``."""
    target, value = written_place(statement)
    if isinstance(target, A.ArrayAccessNode):
        element, component = target.array_expr, target.index_expr
    elif isinstance(target, A.MemberAccessNode) and target.member in _COMPONENTS:
        element = target.object_expr
        component = _number(_COMPONENTS[target.member])
    elif isinstance(target, A.SwizzleNode) and target.components in _COMPONENTS:
        element = target.vector_expr
        component = _number(_COMPONENTS[target.components])
    else:
        return None
    if not isinstance(element, A.ArrayAccessNode) or not _is_name(
        element.array_expr, name
    ):
        return None
    primitive = element.index_expr
    whole = _dividend(primitive, "/", width)
    if whole is not None and _same(whole, _dividend(component, "%", width)):
        return whole, value
    return (
        A.BinaryOpNode(A.BinaryOpNode(_number(width), "*", primitive), "+", component),
        value,
    )


def _is_name(node, name):
    return isinstance(node, A.IdentifierNode) and node.name == name


def _number(value):
    return A.LiteralNode(value, _UINT)


def _dividend(node, operator, width):
    if (
        isinstance(node, A.BinaryOpNode)
        and node.operator == operator
        and literal_int(node.right) == width
    ):
        return node.left
    return None


def _same(first, second):
    if first is None or type(first) is not type(second):
        return False
    if isinstance(first, A.IdentifierNode):
        return first.name == second.name
    if isinstance(first, A.LiteralNode):
        return first.value == second.value
    if isinstance(first, A.FunctionCallNode):
        return _same(first.function, second.function) and _all_same(
            first.arguments, second.arguments
        )
    if isinstance(first, A.BinaryOpNode):
        return first.operator == second.operator and _all_same(
            [first.left, first.right], [second.left, second.right]
        )
    if isinstance(first, A.UnaryOpNode):
        return first.operator == second.operator and _same(
            first.operand, second.operand
        )
    if isinstance(first, A.MemberAccessNode):
        return first.member == second.member and _same(
            first.object_expr, second.object_expr
        )
    if isinstance(first, A.ArrayAccessNode):
        return _all_same(
            [first.array_expr, first.index_expr], [second.array_expr, second.index_expr]
        )
    return False


def _all_same(first, second):
    return len(first) == len(second) and all(map(_same, first, second))


class IndexWrites:
    """The writes to the index array ``name`` of one entry, whose vectors have ``width`` components."""

    def __init__(self, name, width, settled):
        self.name = name
        self.width = width
        # ``settled(name)`` is the value of a local that never changes, or ``None``.
        self.settled = settled

    def are_partial(self, statements):
        """Whether ``statements`` hold a write of one component."""
        return any(
            component_write(node, self.name, self.width) is not None
            for statement in statements
            for node in statement.walk()
        )

    def joined(self, statements):
        """``statements`` with the writes that fill one primitive as one write of its vector."""
        result = []
        for statement in statements:
            self._inside(statement)
            result.extend(self._unrolled(statement) or [statement])
        index = 0
        while index + self.width <= len(result):
            joined = self._whole(result[index : index + self.width])
            if joined is not None:
                result[index : index + self.width] = [joined]
            index += 1
        return result

    def _inside(self, statement):
        """Join the writes in the blocks of ``statement``."""
        for parent, field, key, node in list(slots(statement)):
            if (
                isinstance(node, A.BlockNode)
                and get_child(parent, field, key) is node
                and self.are_partial([node])
            ):
                node.statements = self.joined(node.statements)
        if isinstance(statement, A.BlockNode) and self.are_partial([statement]):
            statement.statements = self.joined(statement.statements)

    def _whole(self, statements):
        """The one write that ``statements`` make together, or ``None``."""
        parts = {}
        base = None
        for statement in statements:
            found = component_write(statement, self.name, self.width)
            if found is None:
                return None
            number, value = found
            terms, constant = self._sum(number)
            if base is None:
                base = terms
            elif not _all_same(base, terms):
                return None
            if constant in parts or not is_pure(value):
                return None
            parts[constant] = value
        first = min(parts)
        if first % self.width or sorted(parts) != list(
            range(first, first + self.width)
        ):
            return None
        primitive = self._primitive(base, first)
        if primitive is None:
            return None
        values = [parts[first + lane] for lane in range(self.width)]
        vector = A.FunctionCallNode(A.IdentifierNode(f"uvec{self.width}"), values)
        place = A.ArrayAccessNode(A.IdentifierNode(self.name), primitive)
        return A.ExpressionStatementNode(A.AssignmentNode(place, vector))

    def _sum(self, node):
        """``(terms, constant)`` whose sum is ``node``."""
        node = _plain(node)
        value = literal_int(node)
        if value is not None:
            return [], value
        if isinstance(node, A.BinaryOpNode) and node.operator == "+":
            left, first = self._sum(node.left)
            right, second = self._sum(node.right)
            return [*left, *right], first + second
        if isinstance(node, A.BinaryOpNode) and node.operator == "*":
            factors = literal_int(_plain(node.left)), literal_int(_plain(node.right))
            if None not in factors:
                return [], factors[0] * factors[1]
        if isinstance(node, A.IdentifierNode):
            known = self.settled(node.name)
            if known is not None:
                return self._sum(known)
        return [node], 0

    def _primitive(self, terms, constant):
        """The index of the primitive whose first component is the sum of ``terms`` and ``constant``."""
        quotient = None
        for term in terms:
            factor = self._quotient(term)
            if factor is None:
                return None
            quotient = (
                factor if quotient is None else A.BinaryOpNode(quotient, "+", factor)
            )
        rest = constant // self.width
        if quotient is None:
            return _number(rest)
        if rest:
            quotient = A.BinaryOpNode(quotient, "+", _number(rest))
        return quotient

    def _quotient(self, term):
        """``term / width`` where ``term`` is a multiple of it."""
        if not isinstance(term, A.BinaryOpNode) or term.operator != "*":
            return None
        for factor, other in (term.left, term.right), (term.right, term.left):
            value = literal_int(_plain(factor))
            if value is None or value % self.width:
                continue
            other = clone(_plain(other))
            many = value // self.width
            return other if many == 1 else A.BinaryOpNode(other, "*", _number(many))
        return None

    def _unrolled(self, statement):
        """The statements of a loop over a few components, or ``None`` when they do not make whole vectors."""
        if not isinstance(statement, A.ForNode):
            return None
        counter = _counted(statement)
        body = statement.body
        body = body.statements if isinstance(body, A.BlockNode) else [body]
        if counter is None or not all(
            component_write(item, self.name, self.width) is not None for item in body
        ):
            return None
        name, values = counter
        if any(_writes(item, name) for item in body):
            return None
        written = [_with_value(item, name, v) for v in values for item in body]
        joined = self.joined(written)
        return None if self.are_partial(joined) else joined


def _plain(node):
    """``node`` without conversions to a 32-bit integer."""
    while (
        isinstance(node, A.FunctionCallNode)
        and getattr(node.function, "name", None) in ("uint", "int")
        and len(node.arguments) == 1
    ):
        node = node.arguments[0]
    return node


def _counted(loop):
    """``(name, values)`` of the counter of a short loop with constant bounds, or ``None``."""
    init = loop.init[0] if isinstance(loop.init, list) and loop.init else loop.init
    if isinstance(init, A.ExpressionStatementNode):
        init = init.expression
    if not isinstance(init, A.VariableNode):
        return None
    name, start = init.name, literal_int(_plain(init.initial_value))
    test, step = loop.condition, loop.update
    step = step[0] if isinstance(step, list) and len(step) == 1 else step
    if isinstance(step, A.ExpressionStatementNode):
        step = step.expression
    if (
        start is None
        or not isinstance(test, A.BinaryOpNode)
        or not _is_name(test.left, name)
        or test.operator not in ("<", "<=", "!=")
        or not isinstance(step, A.UnaryOpNode)
        or step.operator != "++"
        or not _is_name(step.operand, name)
    ):
        return None
    end = literal_int(_plain(test.right))
    if end is None:
        return None
    end += test.operator == "<="
    return (name, range(start, end)) if 0 < end - start <= _LONGEST_LOOP else None


def _writes(statement, name):
    return any(
        isinstance(node, A.VariableNode)
        and node.name == name
        or isinstance(node, A.AssignmentNode)
        and _is_name(node.target, name)
        or isinstance(node, A.UnaryOpNode)
        and node.operator in ("++", "--", "&")
        and _is_name(node.operand, name)
        for node in statement.walk()
    )


def _with_value(statement, name, value):
    copy = clone(statement)
    for parent, field, key, node in list(slots(copy)):
        if _is_name(node, name):
            set_child(parent, field, key, _number(value))
    return copy
