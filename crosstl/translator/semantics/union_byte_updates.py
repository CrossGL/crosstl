"""Updates of one component of a ``u8vec4`` that a union holds, written as an assignment.

Word storage carries ``union { float f; uchar4 b; }`` as one 32-bit word. The generators write ``v.b.x = e`` as an
update of that word, and refused ``v.b.x ^= e``. :func:`write_out_union_byte_updates` makes it
``v.b.x = uint8(v.b.x ^ e)`` where the statement stands alone and its place can be evaluated twice, which
is C's meaning of it. ``v.b.x++`` is ``v.b.x += 1``. ``v.b.xy = e`` writes each component from a copy of ``e``.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import call, child_slots, clone, get_child, set_child
from .type_aliases import resolve_program_alias_types
from .union_word_views import (
    _UPDATES,
    _attribute,
    _Rewriter,
    _side_effect_free,
    _Unions,
    _value_shape,
)

__all__ = ["write_out_union_byte_updates"]

_TARGETS = frozenset(
    {"directx", "opengl", "slang", "vulkan", "spirv", "wgsl", "rust", "mojo"}
)
_ELEMENTS = {"i": "int8", "u": "uint8"}


def _with_letters(place, letters):
    """A copy of the member access ``place`` that names the components ``letters`` instead."""
    vector = place.object_expr if hasattr(place, "object_expr") else place.vector_expr
    return A.MemberAccessNode(clone(vector), letters)


class _Updates(_Rewriter):
    def __init__(self, program, unions, target, members):
        super().__init__(program, unions, target)
        self.members = members

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        if isinstance(node, A.ExpressionStatementNode):
            node.expression = self._written(node.expression)
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            written = self._components_written(node, child)
            if written is not None:
                set_child(node, field, key, written)
                child = written
            if isinstance(node, (A.BlockNode, A.CaseNode)) and isinstance(
                child, A.AssignmentNode
            ):
                self._written(child)
            self._walk(child)
        if isinstance(node, A.ForNode):
            node.update = self._written(node.update)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()

    def _written(self, node):
        """``node``, an expression whose value nothing reads, as a plain assignment where it updates such a byte."""
        if isinstance(node, A.UnaryOpNode) and node.operator in ("++", "--"):
            element = self._element_of(node.operand)
            if element is None:
                return node
            one = A.LiteralNode(1, A.PrimitiveType("int"))
            location = getattr(node, "source_location", None)
            node = A.AssignmentNode(node.operand, one, f"{node.operator[0]}=")
            node.source_location = location
        elif not isinstance(node, A.AssignmentNode) or node.operator not in _UPDATES:
            return node
        else:
            element = self._element_of(node.target)
        if element is not None:
            updated = A.BinaryOpNode(clone(node.target), node.operator[:-1], node.value)
            set_child(node, "value", None, call(element, [updated]))
            node.operator = "="
            self.changed += 1
        return node

    def _components_written(self, parent, statement):
        """The block that writes several components of such a vector one by one, where ``statement`` does that."""
        if isinstance(statement, A.ExpressionStatementNode):
            node = statement.expression
        else:
            node = statement if isinstance(parent, (A.BlockNode, A.CaseNode)) else None
        if not isinstance(node, A.AssignmentNode):
            return None
        place, operator = node.target, node.operator
        letters = getattr(place, "member", None) or getattr(place, "components", "")
        if (
            len(letters) < 2
            or len(set(letters)) < len(letters)
            or not (set(letters) <= set("xyzw") or set(letters) <= set("rgba"))
            or (operator != "=" and operator not in _UPDATES)
        ):
            return None
        element = self._element_of(_with_letters(place, letters[0]))
        if element is None:
            return None
        value = node.value
        if operator != "=":
            value = A.BinaryOpNode(clone(place), operator[:-1], value)
        self.temporaries += 1
        while self.scope.is_declared(f"crossgl_union_bytes{self.temporaries}"):
            self.temporaries += 1
        name = f"crossgl_union_bytes{self.temporaries}"
        vector = {"int8": "i8vec", "uint8": "u8vec"}[element] + str(len(letters))
        statements = [
            A.VariableNode(
                name, A.NamedType(vector), initial_value=call(vector, [value])
            )
        ]
        for letter, component in zip(letters, "xyzw"):
            lane = A.MemberAccessNode(A.IdentifierNode(name), component)
            write = A.AssignmentNode(_with_letters(place, letter), lane, "=")
            statements.append(A.ExpressionStatementNode(write))
        self.changed += 1
        return A.BlockNode(statements)

    def _element_of(self, place):
        """The type of the byte that ``place`` names in a union's vector of four, or ``None``."""
        if isinstance(place, A.MemberAccessNode):
            vector, lane = place.object_expr, place.member
        elif isinstance(place, A.SwizzleNode):
            vector, lane = place.vector_expr, place.components
        elif isinstance(place, A.ArrayAccessNode):
            vector, lane = place.array_expr, "x"
        else:
            return None
        if (
            len(lane) != 1
            or not isinstance(vector, A.MemberAccessNode)
            or vector.member not in self.members
            or not _side_effect_free(place)
        ):
            return None
        union = self._struct_of(vector.object_expr)
        return self.members[vector.member].get(union)


def write_out_union_byte_updates(program, target) -> int:
    """Write the updates of single bytes of unions in ``program`` as assignments; returns how many there were."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    unions = [
        struct
        for struct in program.structs or []
        if _attribute(struct, "union_layout") is not None
    ]
    if not unions:
        return 0
    aliases = resolve_program_alias_types(program)
    members = {}
    for struct in unions:
        for member in struct.members or []:
            kind, bits, lanes = _value_shape(member.member_type, aliases) or ("", 0, 0)
            if (bits, lanes) == (8, 4):
                members.setdefault(member.name, {})[struct.name] = _ELEMENTS[kind]
    if not members:
        return 0
    known = _Unions(program, plans=False)
    updates = _Updates(program, known, target, members)
    updates.run_program()
    return updates.changed
