"""Clip and cull distances that a structure spreads over several members, as one array member for each kind.

HLSL numbers them: ``float a : SV_ClipDistance0; float2 b : SV_ClipDistance1`` are three elements of one array
(:mod:`..codegen.stage_distance_layout`). The vertices of a mesh shader hold the array itself in GLSL, SPIR-V, Metal
and Slang, and slangc takes one member for each kind in a vertex shader's result too (:mod:`.metal_clip_distances` does
that for Metal). The structure gets the array ``cgl_clip_distances`` or ``cgl_cull_distances``; ``v.b`` becomes a vector of its elements, and a store to
``v.b`` or ``v.b.y`` stores the elements.
"""

from __future__ import annotations

from .. import ast as A
from ..refusals import TargetRefusal
from .hub_types import call_name, iter_structs
from .mesh_primitive_inputs import _attribute_names, _entry_parameters
from .rewrite import child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker
from .stage_distances import distance_slots
from .stage_io_arrays import size_distance_members
from .stage_varyings import (
    int_literal,
    literal_int,
    semantic,
    stage_name,
    stages,
    type_name,
)

__all__ = ["join_distance_members"]

_TARGETS = frozenset({"opengl", "vulkan", "metal", "slang"})
_NAMES = {
    "gl_ClipDistance": "cgl_clip_distances",
    "gl_CullDistance": "cgl_cull_distances",
}
_LANES = "xyzw"


def _refuse(what, _category=None):
    raise TargetRefusal(f"clip or cull distances of a structure: {what}")


def _innermost(declared):
    while isinstance(declared, A.ArrayType):
        declared = declared.element_type
    return type_name(declared)


def _spread_structures(program, target):
    """The names of the structures whose distances this target needs in one member."""
    mesh = {
        _innermost(parameter.param_type)
        for parameter in _entry_parameters(program, "mesh")
        if "vertices" in _attribute_names(parameter)
    }
    results = set()
    if target == "slang":
        results = {
            type_name(stage.entry_point.return_type)
            for stage in stages(program)
            if stage_name(stage) == "vertex" and stage.entry_point is not None
        }
    return mesh, results


def _joined(struct, lone_shapes):
    """The slots of the kinds of distance that ``struct`` has to hold in one member, by member name.

    A kind with one member is among them where that member has one of ``lone_shapes``.
    """
    slots = distance_slots(struct, _refuse)
    joined = {}
    for builtin in _NAMES:
        kind = [slot for slot in slots if slot.builtin == builtin]
        lone = any(slot.shape in lone_shapes for slot in kind)
        if len(kind) > 1 or lone:
            joined.update({slot.name: slot for slot in kind})
    return joined


def _lanes(elements):
    """The value of a member that several elements hold, which a store writes one by one."""
    value = A.FunctionCallNode(A.IdentifierNode(f"vec{len(elements)}"), elements)
    value.distance_lanes = True
    return value


def _is_lanes(node):
    return getattr(node, "distance_lanes", False)


class _Elements(ScopedWalker):
    infers_locals = True

    def __init__(self, program, joined):
        super().__init__(program)
        self.joined = joined
        self.members = {
            struct.name: [member.name for member in struct.members]
            for struct in iter_structs(program)
            if struct.name in joined
        }
        self.count = 0

    def _walk(self, node):
        if isinstance(node, A.MemberAccessNode):
            self.note(node)
        super()._walk(node)
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            replacement = self.replacement(child)
            if replacement is not None:
                set_child(node, field, key, replacement)

    def note(self, node):
        """Remember the slot of a member access while the type of its object can still be inferred."""
        struct = self.scope.node_type(node.object_expr)
        slot = self.joined.get(type_name(struct), {}).get(node.member)
        if slot is not None:
            node.distance_slot = slot

    def replacement(self, node):
        if isinstance(node, A.MemberAccessNode):
            slot = getattr(node, "distance_slot", None)
            if slot is not None:
                return self.member(node, slot)
            if _is_lanes(node.object_expr):
                positions = [_LANES.find(c) for c in _xyzw(node.member)]
                parts = [clone(node.object_expr.arguments[p]) for p in positions]
                return parts[0] if len(parts) == 1 else _lanes(parts)
        elif isinstance(node, A.ArrayAccessNode):
            slot = getattr(node.array_expr, "distance_slot", None)
            position = literal_int(node.index_expr)
            if _is_lanes(node.array_expr):
                if position is None:
                    _refuse("a component at a run-time index")
                return clone(node.array_expr.arguments[position])
            if slot is not None and slot.shape == "array":
                node.array_expr = self.array(node.array_expr, slot)
                if slot.offset:
                    node.index_expr = (
                        int_literal(slot.offset + position)
                        if position is not None
                        else A.BinaryOpNode(
                            node.index_expr, "+", int_literal(slot.offset)
                        )
                    )
                return node
        elif isinstance(node, A.ExpressionStatementNode):
            return self.store(node)
        elif isinstance(node, A.FunctionCallNode):
            if self.joined.get(call_name(node)) and node.arguments:
                return A.FunctionCallNode(
                    node.function, self.constructed(call_name(node), node.arguments)
                )
        return None

    @staticmethod
    def array(node, slot):
        return A.MemberAccessNode(node.object_expr, _NAMES[slot.builtin])

    def constructed(self, name, arguments):
        """The arguments of a constructor of ``name``, with an array for the distances of one kind."""
        names, joined = self.members[name], self.joined[name]
        if len(arguments) != len(names):
            _refuse(f"a constructor of '{name}' with {len(arguments)} values")
        given = dict(zip(names, arguments))
        result, done = [], set()
        for member in names:
            slot = joined.get(member)
            if slot is None:
                result.append(given[member])
            elif slot.builtin not in done:
                done.add(slot.builtin)
                kind = sorted(
                    (s for s in joined.values() if s.builtin == slot.builtin),
                    key=lambda s: s.offset,
                )
                elements = [e for s in kind for e in self.values(given[s.name], s)]
                result.append(A.ArrayLiteralNode(elements))
        return result

    @staticmethod
    def values(value, slot):
        """The elements that ``value`` gives the member of ``slot``."""
        if slot.shape == "scalar":
            return [value]
        if not is_pure(value):
            _refuse(f"a call for the member '{slot.name}' in a constructor")
        if slot.shape == "array":
            access, places = A.ArrayAccessNode, map(int_literal, range(slot.count))
        else:
            access, places = A.MemberAccessNode, _LANES[: slot.count]
        return [access(clone(value), place) for place in places]

    def member(self, node, slot):
        if slot.shape == "array":
            return None
        elements = [
            A.ArrayAccessNode(
                self.array(clone(node), slot), int_literal(slot.offset + index)
            )
            for index in range(slot.count)
        ]
        return elements[0] if slot.shape == "scalar" else _lanes(elements)

    def store(self, node):
        """The stores of each element for a store to a vector member."""
        assignment = node.expression
        if not isinstance(assignment, A.AssignmentNode):
            return None
        target = getattr(assignment, "target", None)
        if not _is_lanes(target):
            return None
        value, statements = assignment.value, []
        known = self.scope.infer(value)
        if not is_pure(value) or not _is_lanes(value):
            self.count += 1
            name = f"cgl_distances_{self.count}"
            lanes = known.lanes if known is not None else len(target.arguments)
            kind = (
                A.PrimitiveType("float")
                if lanes == 1
                else A.VectorType(A.PrimitiveType("float"), lanes)
            )
            statements.append(A.VariableNode(name, kind, value))
            parts = [
                (
                    A.IdentifierNode(name)
                    if lanes == 1
                    else A.MemberAccessNode(A.IdentifierNode(name), _LANES[index])
                )
                for index in range(len(target.arguments))
            ]
        else:
            parts = value.arguments
        for element, part in zip(target.arguments, parts):
            statements.append(
                A.ExpressionStatementNode(
                    A.AssignmentNode(element, clone(part), assignment.operator)
                )
            )
        return A.BlockNode(statements)


def _xyzw(lanes):
    return lanes.translate(str.maketrans("rgbastpq", "xyzwxyzw"))


def _declare(struct, joined):
    members, declared = [], set()
    for member in struct.members:
        slot = joined.get(member.name)
        if slot is None:
            members.append(member)
            continue
        if slot.builtin in declared:
            continue
        declared.add(slot.builtin)
        size = sum(s.count for s in joined.values() if s.builtin == slot.builtin)
        for attribute in member.attributes or []:
            if str(attribute.name) == str(semantic(member)):
                attribute.name = slot.builtin
        member.name = _NAMES[slot.builtin]
        member.member_type = A.ArrayType(A.PrimitiveType("float"), size)
        members.append(member)
    struct.members = members


def join_distance_members(program, target) -> None:
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    mesh, results = _spread_structures(program, target)
    found = {}
    for struct in iter_structs(program):
        if isinstance(struct, A.StructNode) and struct.name in mesh | results:
            lone_shapes = {"scalar", "vector"} if struct.name in mesh else ()
            size_distance_members(program, struct.members)
            joined = _joined(struct, lone_shapes)
            if joined:
                found[struct.name] = (struct, joined)
    if not found:
        return
    _Elements(
        program, {name: joined for name, (_, joined) in found.items()}
    ).run_program()
    for struct, joined in found.values():
        _declare(struct, joined)
