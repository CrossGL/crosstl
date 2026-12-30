"""64-bit members of a union, held as pairs of 32-bit words.

Metal, CUDA and HIP programs take a 64-bit number apart through a union:

.. code-block:: c

    union Words { ulong whole; struct { uint low, high; } half; ushort lanes[4]; };

HLSL, GLSL, SPIR-V, WGSL, Slang, Rust and Mojo output keep a union as 32-bit words (:mod:`.union_word_views`) and had no
view of 64 bits. :func:`split_wide_union_members` gives such a member the type ``uvec2``, which those views carry, and
converts its value where it is read and written:

.. code-block:: glsl

    x = u.whole;       ->   x = packUint2x32(u.whole);
    u.whole += y;      ->   u.whole = unpackUint2x32(uint64(packUint2x32(u.whole) + y));

The first word is the lower half, in the little-endian byte order that ``@union_layout`` requires. Two 64-bit numbers,
``ulong2`` or ``ulong a[2]``, are a ``uvec4``. A field of a structure that only unions and local variables hold is
written the same way. A structure keeps its members, and the generator names the one it cannot carry, if the program
takes the address of one, hands it to a parameter that is written to, or uses the value of an assignment to it.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import ast as A
from .declared_types import _type_references
from .hub_types import call_name, iter_functions, type_from_node
from .rewrite import call, child_slots, clone, get_child, is_pure, set_child
from .scoped_walk import parameter_type
from .union_word_views import (
    _attribute,
    _int,
    _Rewriter,
    _side_effect_free,
    _type_name,
    _Unions,
)

__all__ = ["split_wide_union_members"]

# The targets that declare unions themselves.
_KEEP = frozenset({"cgl", "crossgl", "cuda", "hip", "metal", "msl", "opencl"})
_KINDS = {"u": "uint64", "i": "int64", "f": "double"}
_PAIRS = ("xy", "zw")
_COMPONENTS = {"x": 0, "y": 1, "r": 0, "g": 1, "s": 0, "t": 1}


@dataclass(frozen=True)
class _Wide:
    """A member of 64-bit numbers: their kind, and whether it is a number, a vector of two or an array of two."""

    kind: str
    shape: str

    def words(self):
        """The type of 32-bit words that takes the member's place."""
        lanes = 2 if self.shape == "scalar" else 4
        return A.VectorType(A.PrimitiveType("uint"), lanes)


def _wide_type(type_node, aliases):
    """The :class:`_Wide` of ``type_node``, or ``None``."""
    name = _type_name(type_node)
    if name in aliases:
        type_node = aliases[name]
    shape = "scalar"
    if isinstance(type_node, A.ArrayType):
        found = _wide_type(type_node.element_type, aliases)
        if found is None or found.shape != "scalar" or _int(type_node.size) != 2:
            return None
        return _Wide(found.kind, "array")
    hub = type_from_node(type_node)
    if hub is None or hub.bits != 64 or hub.kind not in _KINDS or hub.lanes > 2:
        return None
    if hub.lanes == 2:
        shape = "vector"
    return _Wide(hub.kind, shape)


def _joined(kind, words):
    if kind == "f":
        return call("packDouble2x32", [words])
    joined = call("packUint2x32", [words])
    return joined if kind == "u" else call(_KINDS[kind], [joined])


def _split(kind, value):
    if kind == "f":
        return call("unpackDouble2x32", [call("double", [value])])
    return call("unpackUint2x32", [call("uint64", [value])])


def _literal(value):
    return A.LiteralNode(value, A.PrimitiveType("int"))


@dataclass
class _Use:
    """A place that names 64 bits of a member, or all of it, under ``parent``."""

    parent: A.ASTNode
    field: str
    key: object
    owner: str
    wide: _Wide
    # The access to the member itself, and the number it takes from it: an integer, the subscript that holds the
    # index, or ``None`` for the whole member.
    member: A.ASTNode
    index: object = None

    def words(self):
        """The ``uvec2`` of the number that this place names, or the words of the whole member."""
        member = clone(self.member)
        if self.index is None:
            return member
        if isinstance(self.index, int):
            return A.MemberAccessNode(member, _PAIRS[self.index])
        low = A.BinaryOpNode(clone(self.index.index_expr), "*", _literal(2))
        high = A.BinaryOpNode(clone(low), "+", _literal(1))
        return call(
            "uvec2",
            [A.ArrayAccessNode(member, low), A.ArrayAccessNode(clone(member), high)],
        )

    def value(self):
        kind = self.wide.kind
        if self.index is not None or self.wide.shape == "scalar":
            return _joined(kind, self.words())
        parts = [
            _joined(kind, A.MemberAccessNode(clone(self.member), pair))
            for pair in _PAIRS
        ]
        if self.wide.shape == "array":
            return A.ArrayLiteralNode(parts)
        return call({"u": "u64vec2", "i": "i64vec2", "f": "dvec2"}[kind], parts)


def _split_value(wide, value):
    """The words of ``value``, which a member of type ``wide`` takes as a whole; ``None`` if it can't be written."""
    if wide.shape == "scalar":
        return _split(wide.kind, value)
    if isinstance(value, A.ArrayLiteralNode) and len(value.elements) == 2:
        parts = value.elements
    elif not is_pure(value):
        return None
    elif wide.shape == "vector":
        parts = [A.MemberAccessNode(clone(value), letter) for letter in "xy"]
    else:
        parts = [A.ArrayAccessNode(clone(value), _literal(i)) for i in (0, 1)]
    return call("uvec4", [_split(wide.kind, part) for part in parts])


def _reference_parameters(program):
    """``{function name: positions of the parameters that it writes to or points with}``."""
    found = {}
    for function in iter_functions(program):
        for position, parameter in enumerate(function.parameters or []):
            qualifiers = {str(q).lower() for q in parameter.qualifiers or []}
            if isinstance(
                parameter_type(parameter), (A.ReferenceType, A.PointerType)
            ) or qualifiers & {"out", "inout"}:
                found.setdefault(function.name, set()).add(position)
    return found


class _Uses(_Rewriter):
    """The places of ``wide`` members that a program names, and the structures with a use that words can't carry."""

    def __init__(self, program, unions, target, wide):
        super().__init__(program, unions, target)
        self.wide = wide
        self.names = {name for members in wide.values() for name in members}
        self.references = _reference_parameters(program)
        self.returns = {
            function.name: function.return_type for function in iter_functions(program)
        }
        self.uses, self.kept, self.unread = [], set(), set()

    def _type_of(self, expr):
        found = super()._type_of(expr)
        if found is None and isinstance(expr, A.FunctionCallNode):
            return self.returns.get(call_name(expr))
        return found

    def _member(self, node):
        """``(structure, wide type)`` of the member that ``node`` names, or ``None``."""
        if not isinstance(node, A.MemberAccessNode) or node.member not in self.names:
            return None
        owner = self._struct_of(node.object_expr)
        if owner is None:
            # A component of a vector, or a structure whose type the walk doesn't know.
            owners = self.unions.owners[node.member]
            if len(owners) > 1 or node.member in _COMPONENTS:
                self.kept.update(owners)
                return None
            owner = next(iter(owners))
        wide = self.wide.get(owner, {}).get(node.member)
        return (owner, wide) if wide is not None else None

    def _use(self, parent, field, key, node):
        """The :class:`_Use` of ``node``, or ``None`` where it names no such member."""
        found = self._member(node)
        if found is not None:
            return _Use(parent, field, key, *found, node)
        if isinstance(node, A.ArrayAccessNode):
            inner, index = node.array_expr, node.index_expr
        elif isinstance(node, A.MemberAccessNode):
            inner, index = node.object_expr, node.member
        elif isinstance(node, A.SwizzleNode):
            inner, index = node.vector_expr, node.components
        else:
            return None
        found = self._member(inner)
        if found is None:
            return None
        owner, wide = found
        if isinstance(index, str):
            index = _COMPONENTS.get(index)
        elif _int(index) is not None:
            index = _int(index)
        else:
            index = node if _side_effect_free(index) else None
        if wide.shape == "scalar" or index is None or index in (-1, 2, 3):
            self.kept.add(owner)
            return None
        return _Use(parent, field, key, owner, wide, inner, index)

    def _walk(self, node):
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        scoped = isinstance(node, (A.BlockNode, A.ForNode))
        if scoped:
            self.scope.push()
        if isinstance(node, A.ExpressionStatementNode):
            node.expression = self._step(node.expression)
            self.unread.add(id(node.expression))
        elif isinstance(node, (A.BlockNode, A.CaseNode)):
            self.unread.update(id(statement) for statement in node.statements or [])
        elif isinstance(node, A.ForNode):
            node.update = self._step(node.update)
            self.unread.update((id(node.init), id(node.update)))
        self._visit_initializer(node)
        for field, key in list(child_slots(node)):
            self._visit_slot(node, field, key)
        if isinstance(node, A.VariableNode):
            self.scope.declare(node.name, node.var_type)
        if scoped:
            self.scope.pop()

    def _visit_slot(self, parent, field, key):
        child = get_child(parent, field, key)
        use = self._use(parent, field, key, child)
        if use is None:
            self._walk(child)
            return
        if self._refused(use, child):
            self.kept.add(use.owner)
        self.uses.append(use)
        self._walk(use.member.object_expr)
        if isinstance(use.index, A.ASTNode):
            self._visit_slot(use.index, "index_expr", None)

    def _step(self, node):
        """``node``, a statement's expression, with ``place++`` written as ``place += 1``."""
        if not isinstance(node, A.UnaryOpNode) or node.op not in ("++", "--"):
            return node
        if self._use(node, "operand", None, node.operand) is None:
            return node
        one = A.LiteralNode(1, A.PrimitiveType("int"))
        stepped = A.AssignmentNode(node.operand, one, f"{node.op[0]}=")
        stepped.source_location = getattr(node, "source_location", None)
        return stepped

    def _refused(self, use, place):
        """Whether the words of a member can't stand for ``place``, which ``use`` describes."""
        parent = use.parent
        role = self._role(parent, use.field)
        whole = use.index is None and use.wide.shape != "scalar"
        if role == "address" or role == "update":
            return True
        if role == "write":
            if id(parent) not in self.unread or isinstance(use.index, A.ASTNode):
                return True
            if parent.operator != "=":
                return whole or not _side_effect_free(place)
            return whole and _split_value(use.wide, parent.value) is None
        if isinstance(parent, A.FunctionCallNode) and use.field == "arguments":
            if use.key in self.references.get(call_name(parent), ()):
                return True
        if whole or isinstance(use.index, A.ASTNode):
            return not _side_effect_free(place)
        return False

    def _visit_initializer(self, node):
        """Note the values of members that a constructor gives a structure."""
        if isinstance(node, A.FunctionCallNode):
            name, field = call_name(node), "arguments"
        elif isinstance(node, A.ConstructorNode):
            name, field = _type_name(node.constructor_type), "arguments"
        else:
            if isinstance(node, A.VariableNode) and isinstance(
                node.initial_value, A.ArrayLiteralNode
            ):
                declared = _type_name(node.var_type)
                if declared in self.wide:
                    self.kept.add(declared)
            return
        members = self.wide.get(name)
        values = getattr(node, field) or []
        if not members or (len(values) == 1 and self._struct_of(values[0]) == name):
            return
        for position, (member, value) in enumerate(
            zip(self.unions.structs[name].members, values)
        ):
            wide = members.get(member.name)
            if wide is None:
                continue
            if wide.shape != "scalar" and _split_value(wide, value) is None:
                self.kept.add(name)
            self.uses.append(_Use(node, field, position, name, wide, None))


def _write(use):
    """Write the words that ``use`` describes in the place of its number."""
    parent = use.parent
    if use.member is None:  # The value of a member that a constructor takes.
        value = get_child(parent, use.field, use.key)
        set_child(parent, use.field, use.key, _split_value(use.wide, value))
        return
    if not isinstance(parent, A.AssignmentNode) or use.field not in ("target", "left"):
        set_child(parent, use.field, use.key, use.value())
        return
    value = parent.value
    if parent.operator != "=":
        value = A.BinaryOpNode(use.value(), parent.operator[:-1], value)
        parent.operator = "="
    if use.index is None:
        value = _split_value(use.wide, value)
    else:
        value = _split(use.wide.kind, value)
    set_child(parent, use.field, use.key, use.words())
    set_child(parent, "value", None, value)


def _held_by_unions(program, unions):
    """The names of the unions, and of the structures that no other memory than a union's holds."""
    found = {
        name
        for name, struct in unions.structs.items()
        if _attribute(struct, "union_layout") is not None
    }
    nested = set()
    for name in found:
        for member in unions.structs[name].members or []:
            struct = unions.struct_named(member.member_type)
            if struct is not None and struct.name not in found:
                nested.add(struct.name)
    if not nested:
        return found
    others = [
        *(program.global_variables or []),
        *(program.cbuffers or []),
        *(s for s in unions.structs.values() if s.name not in found),
    ]
    for function in iter_functions(program):
        others.extend(
            parameter
            for parameter in function.parameters or []
            if unions.struct_named(parameter_type(parameter)) is None
        )
    for node in others:
        nested -= _type_references(node, frozenset())
    return found | nested


def split_wide_union_members(program, target) -> int:
    """Hold the 64-bit members of the program's unions as 32-bit words; returns how many places name one."""
    if str(target or "").lower() in _KEEP or not isinstance(program, A.ShaderNode):
        return 0
    if not any(
        _attribute(node, "union_layout") is not None for node in program.structs or []
    ):
        return 0
    unions = _Unions(program, plans=False)
    wide = {}
    for name in _held_by_unions(program, unions):
        members = {
            member.name: _wide_type(member.member_type, unions.aliases)
            for member in unions.structs[name].members or []
        }
        members = {key: found for key, found in members.items() if found is not None}
        if members:
            wide[name] = members
    if not wide:
        return 0
    uses = _Uses(program, unions, str(target), wide)
    uses.run_program()
    written = [use for use in uses.uses if use.owner not in uses.kept]
    # A place inside the index or the value of another one comes later in the walk, so it is written first.
    for use in reversed(written):
        _write(use)
    for name, members in wide.items():
        if name in uses.kept:
            continue
        for member in unions.structs[name].members:
            if member.name in members:
                member.member_type = members[member.name].words()
    return len(written)
