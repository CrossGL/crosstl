"""Arrays of arrays that pass between stages, for GLSL ES and WebGL 2, as arrays of one length.

GLSL ES has no stage input or output that is an array of arrays (GLSL ES 3.20 sections 4.3.4 and 4.3.6). One of the
lengths ``[2][3]`` takes the same locations, in the same order, as one of six elements, so
:func:`flatten_stage_arrays` declares it so:

.. code-block:: glsl

    in vec4 a[6];                      // in vec4 a[2][3];
    a[i * 3 + j]                       // a[i][j]
    vec4[3](a[3], a[4], a[5])          // a[1]

A program that uses such an array in another way, as when it writes a whole row, is refused for GLSL ES. For WebGL the
array stays as it is and the generator refuses it, as it does every array of arrays it cannot write.
"""

from __future__ import annotations

from math import prod

from .. import ast as A
from ..refusals import OpenGLRefusal
from .declared_types import _nodes
from .flat_arrays import _element, _flat_index, _indexed, _integer
from .hub_types import call_name, iter_structs
from .memory_places import literal_int
from .rewrite import call, child_slot_list, clone, get_child, is_pure, set_child
from .scoped_walk import ScopedWalker, program_stages
from .type_aliases import type_constructor_name

__all__ = ["flatten_stage_arrays"]

_TARGETS = frozenset({"gles", "webgl"})


def flatten_stage_arrays(program, target) -> None:
    """Give each array of arrays that is a stage input or output of ``program`` a single length."""
    target = str(target or "").lower()
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return
    members, interfaces = {}, _interfaces(program)
    for struct in iter_structs(program):
        for member in getattr(struct, "members", None) or []:
            sizes = _nested_sizes(getattr(member, "member_type", None))
            if sizes and (
                struct.name in interfaces
                or member.attributes
                or getattr(member, "semantic", None)
            ):
                members[struct.name, member.name] = (member, sizes)
    if not members:
        return
    uses = _Uses(program, members)
    uses.run_program()
    changes = uses.changes()
    if uses.unwritten is not None:
        if target == "webgl":
            return
        member, sizes = members[uses.unwritten]
        rows = "".join(f"[{size}]" for size in sizes)
        raise OpenGLRefusal(
            f"GLSL ES has no stage input or output that is an array of arrays, as '{member.name}{rows}' is, and the "
            "program uses more of it at once than an element or the value of a row; declare it with one length"
        )
    for change in reversed(changes):
        change()
    for member, sizes in members.values():
        member.member_type = A.ArrayType(
            _element(member.member_type), _integer(prod(sizes))
        )


def _interfaces(program):
    """The structures that the entry points take and return."""
    kinds = []
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        if entry is not None:
            kinds.append(entry.return_type)
            kinds += [parameter.param_type for parameter in entry.parameters or []]
    return {getattr(kind, "name", None) for kind in kinds}


def _nested_sizes(declared):
    sizes = []
    while isinstance(declared, A.ArrayType):
        sizes.append(literal_int(declared.size))
        declared = declared.element_type
    return sizes if len(sizes) > 1 and all(sizes) else None


class _Uses(ScopedWalker):
    """Finds the uses of ``members`` while the declared types are still the source's."""

    def __init__(self, program, members):
        super().__init__(program)
        self.members = members
        self.structs = {struct for struct, _member in members}
        self.found = {}
        self.unwritten = None

    def visit(self, node):
        if isinstance(node, A.MemberAccessNode):
            for key in self.members:
                if key[1] == node.member:
                    owner = self.scope.node_type(node.object_expr)
                    if owner is None or getattr(owner, "name", None) == key[0]:
                        self.found[id(node)] = key
                        if owner is None:
                            self.unwritten = key
        elif isinstance(node, (A.ConstructorNode, A.FunctionCallNode)):
            built = getattr(node, "constructor_type", None)
            name = getattr(built, "name", None) or call_name(node)
            if name in self.structs and len(node.arguments or []) > 1:
                self.unwritten = next(key for key in self.members if key[0] == name)

    def changes(self):
        """The changes that write the uses for arrays of one length, those of inner nodes last."""
        changes = []
        inside = set()
        for holder in list(_nodes(self.program)):
            for field, key in child_slot_list(holder):
                node = get_child(holder, field, key)
                if id(node) in inside or not isinstance(node, A.ASTNode):
                    continue
                access = node
                while isinstance(access, A.ArrayAccessNode):
                    access = access.array_expr
                    inside.add(id(access))
                if id(access) in self.found:
                    self._change(changes, holder, field, key, node, access)
        return changes

    def _change(self, changes, holder, field, key, node, access):
        found = self.found[id(access)]
        member, sizes = self.members[found]
        _root, indices = _indexed(node)
        while len(indices) > len(sizes):
            # The last brackets choose a component of the element.
            holder, field, key, node = node, "array_expr", None, node.array_expr
            indices.pop()
        if len(indices) == len(sizes):

            def element():
                _member, own = _indexed(get_child(holder, field, key))
                flat = A.ArrayAccessNode(access, _flat_index(own, sizes))
                set_child(holder, field, key, flat)

            changes.append(element)
            return
        name = type_constructor_name(_element(member.member_type))
        written = isinstance(holder, A.AssignmentNode) and field in ("target", "left")
        if (
            len(indices) != len(sizes) - 1
            or not indices
            or name is None
            or written
            or not isinstance(
                holder, (A.VariableNode, A.AssignmentNode, A.FunctionCallNode)
            )
            or not all(map(is_pure, indices))
            or not is_pure(access)
        ):
            self.unwritten = found
            return

        def row():
            _member, own = _indexed(get_child(holder, field, key))
            elements = [
                A.ArrayAccessNode(
                    clone(access), _flat_index([*map(clone, own), _integer(at)], sizes)
                )
                for at in range(sizes[-1])
            ]
            set_child(holder, field, key, call(f"{name}[{sizes[-1]}]", elements))

        changes.append(row)
