"""8- and 16-bit lane views of a union, read and written through the 32-bit words of its storage.

:mod:`.union_word_views` leaves every narrow member of a union as an array of lanes, ``float16 h[2]`` beside
``uint w``. HLSL and GLSL output read such an array themselves. SPIR-V, WGSL, Slang, Rust and Mojo output store a
union as 32-bit words (:mod:`..codegen.spirv_union_storage`) and refused each lane:

.. code-block:: c

    x = u.h[1];       ->   x = float16(unpackHalf2x16(u.w >> 16u).x);
    u.h[i] = y;       ->   u.w = (u.w & ~(65535u << s)) | (packHalf2x16(vec2(float(y), 0.0)) & 65535u) << s;

:func:`read_union_lanes` writes them so where every use of a view is one lane that is read, or assigned in a statement
of its own with an index that can be evaluated twice. Byte order is little-endian, which ``@union_layout`` requires.
A union with any other use keeps its views, and the generator names the one it cannot carry.

Only a private word may be updated with a load, a mask and a store. Two invocations can update distinct
lanes of the same buffer word. Give the pointer pass a view of the destination lane so its generated store
clears and sets just those bits atomically (:mod:`.memory_views`).

A direct copy between half lanes transfers the stored bits. Even a round trip through a wider floating-point
type can quiet a signaling NaN or replace its payload. Use word operations for those copies on HLSL and GLSL
too, leaving ordinary lane accesses to their generators.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.union_layout import LANE_ELEMENTS, valid_union_lane_layout
from .buffer_array_pointers import is_buffer_type
from .hub_types import call_name, element_type_node
from .memory_pointers import WORD_VIEWS
from .pointer_places import is_pointer_type
from .rewrite import call, child_slots, clone, get_child, set_child
from .type_aliases import resolve_program_alias_types
from .union_word_views import _TARGETS as _WORD_TARGETS
from .union_word_views import (
    _attribute,
    _int,
    _layout,
    _Rewriter,
    _side_effect_free,
    _type_name,
    _Unions,
    _value_shape,
)

__all__ = ["TARGETS", "read_union_lanes"]

TARGETS = frozenset({"mojo", "rust", "slang", "spirv", "vulkan", "wgsl"})
_LANES = frozenset({"float16", "int16", "uint16", "int8", "uint8", "bool"})
_WORDS = "crossgl_words"
_SHARED_SPACES = frozenset(
    {"device", "global", "storage", "groupshared", "shared", "threadgroup", "workgroup"}
)


def _names(declaration):
    return {str(name) for name in getattr(declaration, "qualifiers", None) or []}


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _binary(left, operator, right):
    """``left operator right``, computed here for literals."""
    first, second = _int(left), _int(right)
    if isinstance(left, A.LiteralNode) and isinstance(right, A.LiteralNode):
        value = {
            "&": first & second,
            ">>": first >> second,
            "*": first * second,
            "-": first - second,
        }.get(operator)
        if value is not None:
            return _uint(value)
    if isinstance(right, A.LiteralNode) and second == 0 and operator in ("<<", ">>"):
        return left
    return A.BinaryOpNode(left, operator, right)


def _lane_views(struct):
    """``{member name: (element, bits)}`` of the lane arrays of a union that covers whole words."""
    layout = _layout(struct, "union_layout", 4)
    if layout is None or layout[0] not in (4, 8, 16):
        return {}
    views = {}
    for member in struct.members or []:
        if not isinstance(member.member_type, A.ArrayType):
            continue
        element = LANE_ELEMENTS.get(_type_name(member.member_type.element_type))
        if element is None or element[0] not in _LANES:
            continue
        lanes = layout[0] * 8 // element[1]
        if _int(member.member_type.size) == lanes and valid_union_lane_layout(
            struct, member
        ):
            views[member.name] = element
    return views


def _byte_vectors(struct, aliases):
    """``{member name: element}`` of the ``u8vec4`` and ``i8vec4`` views of a union that is one word."""
    if (_layout(struct, "union_layout", 4) or [0])[0] != 4:
        return {}
    shapes = {
        member.name: _value_shape(member.member_type, aliases)
        for member in struct.members or []
    }
    return {
        name: {"i": "int8", "u": "uint8"}[shape[0]]
        for name, shape in shapes.items()
        if shape is not None and shape[1:] == (8, 4)
    }


def _component(place):
    """``(vector, index)`` of a place that is one component of a vector, or ``None``."""
    if isinstance(place, A.ArrayAccessNode):
        return place.array_expr, place.index_expr
    if isinstance(place, A.MemberAccessNode):
        vector, name = place.object_expr, place.member
    elif isinstance(place, A.SwizzleNode):
        vector, name = place.vector_expr, place.components
    else:
        return None
    letters = "xyzwrgbastpq"
    if len(name) != 1 or name not in letters:
        return None
    return vector, _uint(letters.index(name) % 4)


class _Uses(_Rewriter):
    """The lanes a program reads and writes, and the unions with a use that words cannot carry."""

    def __init__(self, program, unions, target, views, vectors):
        self.buffers = set()
        super().__init__(program, unions, target)
        self.views = views
        self.names = {name for members in views.values() for name in members}
        self.reads, self.writes, self.kept = [], [], set()
        self.lanes = set()
        self.statements = set()
        self.copies = {}
        self.buffer_writes = set()
        self.vectors = vectors
        self.byte_writes = []

    def declared_type(self, declaration):
        """Track shared declarations, leaving explicit buffer layouts to the structured-layout pass."""
        declared = super().declared_type(declaration)
        if _attribute(declaration, "buffer_layout") is None and (
            is_buffer_type(declared)
            or (isinstance(declared, A.ArrayType) and declared.size is None)
            or getattr(declared, "address_space", None) in _SHARED_SPACES
            or not _SHARED_SPACES.isdisjoint(_names(declaration))
        ):
            self.buffers.add((declaration.name, id(declared)))
        return declared

    def _in_buffer(self, record):
        """Follow a record access or a pointer initializer back to its scoped binding."""
        while not isinstance(record, A.IdentifierNode):
            if isinstance(record, A.MemberAccessNode):
                record = record.object_expr
            elif isinstance(record, A.ArrayAccessNode):
                record = record.array_expr
            elif isinstance(record, A.PointerAccessNode):
                record = record.pointer_expr
            elif isinstance(record, A.PointerReinterpretNode):
                record = record.expression
            elif isinstance(record, A.UnaryOpNode) and record.op in ("&", "*"):
                record = record.operand
            elif isinstance(record, A.BinaryOpNode) and record.op in ("+", "-"):
                record = record.left
            else:
                return False
        return (record.name, id(self.scope.lookup(record.name))) in self.buffers

    def _view(self, node):
        """``(union, element, bits)`` of the lane view ``node`` names."""
        if not isinstance(node, A.MemberAccessNode) or node.member not in self.names:
            return None
        union = self._struct_of(node.object_expr)
        element = self.views.get(union, {}).get(node.member)
        return (union, *element) if element is not None else None

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        self._visit(node)
        for field, key in list(child_slots(node)):
            self._walk(get_child(node, field, key))
        if isinstance(node, A.VariableNode):
            if is_pointer_type(node.var_type) and self._in_buffer(node.initial_value):
                self.buffers.add((node.name, id(node.var_type)))
            self.scope.declare(node.name, self.declared_type(node))
        if scoped:
            self.scope.pop()

    def _visit(self, node):
        if isinstance(node, A.FunctionCallNode) and node.arguments:
            self._visit_constructor(call_name(node), node.arguments)
        elif isinstance(node, A.ConstructorNode) and node.arguments:
            self._visit_constructor(_type_name(node.constructor_type), node.arguments)
        elif isinstance(node, A.VariableNode) and isinstance(
            node.initial_value, A.ArrayLiteralNode
        ):
            self._visit_braces(node.var_type)
        if isinstance(node, (A.BlockNode, A.CaseNode)):
            self.statements.update(
                id(getattr(statement, "expression", statement))
                for statement in node.statements or []
            )
        if isinstance(node, A.AssignmentNode) and id(node) in self.statements:
            self._visit_write(node)
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            if isinstance(child, A.ArrayAccessNode) and id(child) not in self.lanes:
                view = self._view(child.array_expr)
                if view is None:
                    continue
                self.lanes.add(id(child.array_expr))
                role = self._role(node, field)
                if role != "value" or not _side_effect_free(child):
                    self.kept.add(view[0])
                else:
                    self.reads.append((node, field, key, child, view))
            elif id(child) not in self.lanes:
                view = self._view(child)
                if view is not None:
                    self.kept.add(view[0])

    def _visit_constructor(self, name, arguments):
        """A union initializer sets the first member, which must stay the first."""
        views = self.views.get(name)
        if views and self.unions.structs[name].members[0].name in views:
            self.kept.add(name)

    def _visit_braces(self, declared):
        while element_type_node(declared) is not None:
            declared = element_type_node(declared)
        self._visit_constructor(_type_name(declared), None)

    def _visit_byte_write(self, assignment):
        """Keep a write of one component of a shared ``u8vec4``."""
        vector, index = _component(assignment.target) or (None, None)
        if not isinstance(vector, A.MemberAccessNode) or not self.vectors:
            return
        record = vector.object_expr
        element = self.vectors.get(self._struct_of(record), {}).get(vector.member)
        if (
            element is not None
            and assignment.operator == "="
            and self._in_buffer(record)
            and _side_effect_free(assignment.target)
        ):
            self.byte_writes.append((assignment, record, index, element))

    def _visit_write(self, assignment):
        self._visit_byte_write(assignment)
        target = assignment.target
        if not isinstance(target, A.ArrayAccessNode):
            return
        view = self._view(target.array_expr)
        if view is None:
            return
        self.lanes.update((id(target), id(target.array_expr)))
        if not _side_effect_free(target):
            self.kept.add(view[0])
            return
        self.writes.append((assignment, view))
        if self._in_buffer(target.array_expr.object_expr):
            self.buffer_writes.add(id(assignment))
        value = assignment.value
        if (
            view[1] == "float16"
            and assignment.operator == "="
            and isinstance(value, A.ArrayAccessNode)
            and _side_effect_free(value)
        ):
            source = self._view(value.array_expr)
            if source is not None and source[1] == "float16":
                self.copies[id(assignment)] = (view[0], source[0])


def _place(access, bits, words):
    """``(word, shift)`` of the lane ``access`` selects; ``words`` is ``(member, count)``."""
    member, count = words
    index = access.index_expr
    index = (
        _uint(_int(index))
        if isinstance(index, A.LiteralNode)
        else call("uint", [clone(index)])
    )
    word = A.MemberAccessNode(clone(access.array_expr.object_expr), member)
    per_word = 32 // bits
    if count > 1:
        step = _uint({2: 1, 4: 2}[per_word])
        word = A.ArrayAccessNode(word, _binary(clone(index), ">>", step))
    lane = _binary(index, "&", _uint(per_word - 1))
    return word, _binary(lane, "*", _uint(bits))


def _read(access, element, bits, words):
    word, shift = _place(access, bits, words)
    if element == "float16":
        halves = call("unpackHalf2x16", [_binary(word, ">>", shift)])
        return call("float16", [A.MemberAccessNode(halves, "x")])
    if element.startswith("int"):
        top = _binary(_uint(32 - bits), "-", shift)
        moved = call("int", [_binary(word, "<<", top)])
        return call(element, [A.BinaryOpNode(moved, ">>", _uint(32 - bits))])
    mask = _uint((1 << bits) - 1)
    return call(element, [A.BinaryOpNode(_binary(word, ">>", shift), "&", mask)])


def _bits_of(value, element):
    if element == "float16":
        zero = A.LiteralNode(0.0, A.PrimitiveType("float"))
        return call("packHalf2x16", [call("vec2", [call("float", [value]), zero])])
    if element == "bool":
        value = call("bool", [value])  # Any other number than zero is stored as one.
    return call("uint", [value])


def _write_view(assignment, record, index, element):
    """Write lane i as ((element *)&record)[i]. Every accepted lane array starts at byte zero."""
    pointer = A.PointerType(A.PrimitiveType(element))
    base = A.PointerReinterpretNode(A.UnaryOpNode("&", record), pointer)
    set_child(assignment, "target", None, A.ArrayAccessNode(base, index))


def _write(assignment, element, bits, words):
    access, value = assignment.target, assignment.value
    if assignment.operator != "=":
        value = A.BinaryOpNode(
            _read(access, element, bits, words), assignment.operator[:-1], value
        )
        value = call(element, [value])
    word, shift = _place(access, bits, words)
    mask = _uint((1 << bits) - 1)
    lane = A.BinaryOpNode(_bits_of(value, element), "&", mask)
    kept = A.UnaryOpNode("~", _binary(clone(mask), "<<", clone(shift)))
    stored = A.BinaryOpNode(
        A.BinaryOpNode(clone(word), "&", kept), "|", _binary(lane, "<<", shift)
    )
    set_child(assignment, "target", None, word)
    assignment.operator = "="
    set_child(assignment, "value", None, stored)


def _word_member(struct):
    """``(name, count)`` of the union's view as unsigned words, declared where it has none."""
    size = _layout(struct, "union_layout", 4)[0]
    count = size // 4
    names = {member.name for member in struct.members}
    for member in struct.members:
        held = member.member_type
        if count == 1 and _type_name(held) in ("uint", "u32"):
            return member.name, count
        if (
            count > 1
            and isinstance(held, A.ArrayType)
            and _type_name(held.element_type) in ("uint", "u32")
            and _int(held.size) == count
        ):
            return member.name, count
    name = _WORDS
    while name in names:
        name += "_"
    held = A.PrimitiveType("uint")
    if count > 1:
        held = A.ArrayType(held, A.LiteralNode(count, A.PrimitiveType("int")))
    arguments = [A.LiteralNode(v, A.PrimitiveType("int")) for v in (0, size, 4)]
    struct.members.append(
        A.StructMemberNode(
            name, held, attributes=[A.AttributeNode("union_member_layout", arguments)]
        )
    )
    return name, count


def read_union_lanes(program, target, *, after_pointers=False) -> int:
    """Read and write the lane views of the program's unions through words.

    The second pass handles unions split after pointer lowering. It can no longer introduce pointers.
    """
    lower_lanes = target in TARGETS
    if (not lower_lanes and target not in _WORD_TARGETS) or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    unions = [
        node
        for node in getattr(program, "structs", None) or []
        if _attribute(node, "union_layout") is not None
    ]
    views = {struct.name: _lane_views(struct) for struct in unions}
    views = {
        name: members
        for name, members in views.items()
        if members
        and (lower_lanes or not after_pointers or ("float16", 16) in members.values())
    }
    aliases = resolve_program_alias_types(program)
    vectors = (
        {} if after_pointers else {s.name: _byte_vectors(s, aliases) for s in unions}
    )
    if not views and not any(vectors.values()):
        return 0
    known = _Unions(program, plans=lower_lanes and bool(views))
    uses = _Uses(program, known, target, views, vectors)
    uses.run_program()
    for assignment, record, index, element in uses.byte_writes:
        _write_view(assignment, record, index, element)
        program.annotations[WORD_VIEWS] = True
    copies = {
        key: owners
        for key, owners in uses.copies.items()
        if uses.kept.isdisjoint(owners)
    }
    buffers = set() if after_pointers else uses.buffer_writes
    if not lower_lanes and not copies and not buffers:
        return len(uses.byte_writes)
    needed = (
        views
        if lower_lanes
        else {owner for owners in copies.values() for owner in owners}
    )
    words = {
        name: _word_member(known.structs[name])
        for name in views
        if name in needed and name not in uses.kept
    }
    changed = len(uses.byte_writes)
    # A lane read inside the index or value of another use comes later in the walk, so inner uses change first.
    for parent, field, key, access, (union, element, bits) in reversed(uses.reads):
        if lower_lanes and union in words and id(parent) not in copies:
            set_child(parent, field, key, _read(access, element, bits, words[union]))
            changed += 1
    for assignment, (union, element, bits) in uses.writes:
        if id(assignment) in copies:
            _, source = copies[id(assignment)]
            raw, shift = _place(assignment.value, bits, words[source])
            set_child(assignment, "value", None, _binary(raw, ">>", shift))
            element = "uint16"
        elif union in uses.kept or (not lower_lanes and id(assignment) not in buffers):
            continue
        if id(assignment) in buffers:
            access = assignment.target
            record = access.array_expr.object_expr
            _write_view(assignment, record, access.index_expr, element)
            if not lower_lanes:
                # HLSL and GLSL need these generated pointers lowered on the first pass.
                program.annotations[WORD_VIEWS] = True
        else:
            _write(assignment, element, bits, words[union])
        changed += 1
    if lower_lanes:
        for name in words:
            struct = known.structs[name]
            struct.members = [m for m in struct.members if m.name not in views[name]]
    return changed
