"""GLSL buffer blocks of one runtime-sized array, as the storage slices the rust-gpu output binds.

GLSL declares a storage buffer as an interface block, ``layout(std430, binding = 0) buffer B { float data[]; } b;``
(GLSL 4.60 section 4.3.9), and the GLSL importer writes an unnamed block the same way, with an instance name of its
own. The block is the CrossGL variable ``b`` of the block type ``B`` with a ``@glsl_buffer_block(std430)`` attribute.
rust-gpu binds a storage buffer of a runtime-sized array as a slice, ``&mut [f32]`` (``&[f32]`` when it is read
only), which is what CrossGL's ``buffer float* b;`` becomes (:mod:`.rust_gpu_interface`). Its elements have the same
offsets as the block's array: std430 gives a scalar or vector array the stride of its element's alignment rounded to
its size, which is the stride of the Rust element, and 3-vectors are padded to 4-vectors either way
(:mod:`.rust_gpu_storage`).

So, before generation, a block is rewritten into that pointer form when all of these hold:

- it is declared at module or stage scope with the ``buffer`` qualifier, a binding, and no initial value;
- its block type is a structure of exactly one member, an array with no size, declared by no other variable and
  named by no other type, parameter or expression;
- its layout is std430 (the default of ``@glsl_buffer_block``); std140 rounds an array's stride up to 16 bytes, so a
  ``float`` array in it does not have the stride of ``&[f32]``;
- every use of the variable is the member, ``b.data``.

The declaration becomes ``buffer float* b`` with the block's binding and access (``readonly`` when the block is),
``b.data`` becomes ``b``, so ``b.data[i]`` is ``b[i]`` and ``b.data.length()`` is the slice's length, and the block
type is removed. A block of any other shape is left alone, and the generator refuses it as before.
"""

from __future__ import annotations

from ..ast import (
    ArrayType,
    IdentifierNode,
    MemberAccessNode,
    NamedType,
    PointerType,
    StructNode,
    TypeNode,
    VariableNode,
)
from ..semantics.rewrite import child_slots, get_child, set_child

__all__ = ["lower_rust_gpu_buffer_blocks"]

_ACCESS_QUALIFIERS = ("readonly", "writeonly", "readwrite")


def _attribute(node, name):
    for attribute in getattr(node, "attributes", None) or []:
        if str(getattr(attribute, "name", "")).lower() == name:
            return attribute
    return None


def _layout(attribute) -> str:
    arguments = list(getattr(attribute, "arguments", None) or [])
    if not arguments:
        return "std430"
    first = arguments[0]
    return str(getattr(first, "name", getattr(first, "value", first))).lower()


def _runtime_array_member(struct):
    """The one member of ``struct`` when it is an array with no size, else ``None``."""
    members = list(getattr(struct, "members", None) or [])
    if len(members) != 1 or getattr(struct, "generic_params", None):
        return None
    member = members[0]
    member_type = getattr(member, "member_type", None)
    if not isinstance(member_type, ArrayType) or member_type.size is not None:
        return None
    if isinstance(member_type.element_type, ArrayType):
        return None
    return member


def _block_candidates(ast):
    """``(variable, struct, member)`` of each block declaration that has the shape the module docstring gives."""
    structs = {
        struct.name: struct
        for struct in getattr(ast, "structs", None) or []
        if isinstance(struct, StructNode)
    }
    scopes = [getattr(ast, "global_variables", None) or []]
    scopes += [
        getattr(stage, "local_variables", None) or []
        for stage in (getattr(ast, "stages", None) or {}).values()
    ]
    candidates = []
    for declarations in scopes:
        for node in declarations:
            if not isinstance(node, VariableNode):
                continue
            block = _attribute(node, "glsl_buffer_block")
            var_type = getattr(node, "var_type", None)
            qualifiers = {
                str(q).lower() for q in getattr(node, "qualifiers", None) or []
            }
            if (
                block is None
                or "buffer" not in qualifiers
                or _layout(block) != "std430"
                or _attribute(node, "binding") is None
                or getattr(node, "initial_value", None) is not None
                or not isinstance(var_type, NamedType)
                or getattr(var_type, "generic_args", None)
            ):
                continue
            struct = structs.get(var_type.name)
            member = _runtime_array_member(struct) if struct is not None else None
            if member is not None:
                candidates.append((node, struct, member))
    return candidates


def _type_names(value, seen):
    """The names of the named types in type tree ``value``, once per distinct type node."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _type_names(item, seen)
        return
    if not isinstance(value, TypeNode) or id(value) in seen:
        return
    seen.add(id(value))
    if isinstance(value, NamedType):
        yield value.name
    for field, item in vars(value).items():
        if field != "parent":
            yield from _type_names(item, seen)


def _node_type_names(node):
    """The named types a node's own type fields mention (``var_type``, ``param_type``, ``return_type``, ...)."""
    seen = set()
    for field, value in vars(node).items():
        if field != "parent":
            yield from _type_names(value, seen)


def _uses(node, names, other_uses, type_mentions) -> None:
    """Count below ``node`` the uses of each variable of ``names`` (``name -> member``) other than its member, in
    ``other_uses``, and the nodes that name each type of ``type_mentions``, by type or as a constructor.
    """
    for name in _node_type_names(node):
        if name in type_mentions:
            type_mentions[name] += 1
    for field, key in child_slots(node):
        child = get_child(node, field, key)
        if isinstance(child, IdentifierNode):
            if child.name in type_mentions:
                type_mentions[child.name] += 1
            if child.name in names and not (
                isinstance(node, MemberAccessNode)
                and field == "object_expr"
                and node.member == names[child.name]
            ):
                other_uses[child.name] += 1
        _uses(child, names, other_uses, type_mentions)


def _type_nodes(node) -> int:
    """The number of named-type mentions a declaration ``node`` holds itself."""
    return sum(1 for _name in _node_type_names(node))


def _rewrite_members(node, names) -> None:
    """``b.data`` as ``b`` below ``node`` for each block ``b`` of ``names`` (``name -> member``), in place."""
    for field, key in list(child_slots(node)):
        child = get_child(node, field, key)
        if isinstance(child, MemberAccessNode):
            target = getattr(child, "object_expr", None)
            if (
                isinstance(target, IdentifierNode)
                and target.name in names
                and child.member == names[target.name]
            ):
                set_child(node, field, key, IdentifierNode(target.name))
                continue
        _rewrite_members(child, names)


def _as_pointer(generator, node, member) -> None:
    """Turn block variable ``node`` into ``buffer T* name`` with the block's binding and access."""
    access = generator.explicit_resource_access(node)
    pointer = PointerType(member.member_type.element_type)
    node.var_type = pointer
    node.vtype = pointer
    qualifiers = [
        q
        for q in list(getattr(node, "qualifiers", None) or [])
        if str(q).lower() not in ("buffer", *_ACCESS_QUALIFIERS)
    ]
    if access == "readonly":
        qualifiers.insert(0, "readonly")
    node.qualifiers = qualifiers + ["buffer"]
    node.attributes = [
        attribute
        for attribute in getattr(node, "attributes", None) or []
        if str(getattr(attribute, "name", "")).lower() != "glsl_buffer_block"
    ]


def lower_rust_gpu_buffer_blocks(generator, ast) -> None:
    """Rewrite ``ast``'s buffer blocks of one runtime-sized array as storage buffer pointers (module docstring)."""
    candidates = _block_candidates(ast)
    if not candidates:
        return
    names = {node.name: member.name for node, _struct, member in candidates}
    other_uses = dict.fromkeys(names, 0)
    type_mentions = {struct.name: 0 for _node, struct, _member in candidates}
    _uses(ast, names, other_uses, type_mentions)
    # A block type is named by its own variable's declaration only; any other mention keeps the block.
    own_mentions = {}
    for node, struct, _member in candidates:
        own_mentions[struct.name] = own_mentions.get(struct.name, 0) + _type_nodes(node)
    lowered = {
        node.name: (node, struct, member)
        for node, struct, member in candidates
        if other_uses[node.name] == 0
        and type_mentions[struct.name] == own_mentions[struct.name]
        and sum(1 for n, s, _m in candidates if s is struct) == 1
    }
    if not lowered:
        return
    _rewrite_members(ast, {name: entry[2].name for name, entry in lowered.items()})
    removed = set()
    for node, struct, member in lowered.values():
        _as_pointer(generator, node, member)
        removed.add(id(struct))
    ast.structs = [s for s in ast.structs if id(s) not in removed]
