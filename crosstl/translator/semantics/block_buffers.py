"""Storage blocks in OpenCL C, Rust and Mojo output: structured buffers, the storage buffer form their generators carry.

rust-gpu binds a storage buffer as a slice or a reference to its element type, and a Mojo kernel receives one as an
``UnsafePointer``. CrossGL also has GLSL's storage block (GLSL 4.60 section 4.3.9), a variable of a structure type
marked ``@glsl_buffer_block``, which GLSL and SPIR-V sources give. The generators bind such a block when it is one runtime
array of a GLSL source. Rust output refused any other, and Mojo output wrote it as a local of the kernel, whose stores
no buffer received. An OpenCL C kernel receives a buffer as a ``__global`` pointer to its elements.

:func:`declare_blocks_as_buffers` declares such a std430 block as the structured buffer with the same bytes:

- a block whose only member is a runtime array, ``struct B { vec3 a[]; }; B v``, is a buffer of the array's elements.
  ``v.a[i]`` becomes ``v[i]`` and ``v.a.length()`` becomes ``int(buffer_dimensions(v))``;
- a block without a runtime array, ``struct B { uint n; vec4 c; }; B v``, is a buffer of one element, and ``v.n``
  becomes ``v[0].n``.

The buffer is marked ``@buffer_layout(std430)``, so that a target whose own layout of the element differs refuses it. A
block whose name a function declares again gets another name first. A block that holds other members before its runtime
array (see :mod:`.block_tails`), an array of blocks and a block with another layout keep their form, which both
generators refuse.

GLSL and HLSL output write blocks themselves, but the atomics of a block's floating-point elements
(GL_EXT_shader_atomic_float) only on structured buffers. There a block of the first kind that such an atomic uses
becomes a buffer, and the others keep their form. GLSL output has the same limit for ``st.total`` and ``v.a[i].sum``,
so there a block of the second kind, or one of a runtime array of structures, becomes a buffer as well.
"""

from __future__ import annotations

from .. import ast as A
from .device_private_globals import _make_names_unique
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import call, clone
from .storage_blocks import (
    StorageBlockNormalizer,
    _declared_names,
    _ends_in_runtime_array,
    _parents,
    _replace,
    _walk,
)

__all__ = ["TARGETS", "declare_array_blocks", "declare_blocks_as_buffers"]

TARGETS = frozenset({"mojo", "opencl", "rust", "webgl"})
_FLOAT_ATOMIC_TARGETS = frozenset({"opengl", "glsl", "directx", "hlsl"})
_GLSL = frozenset({"opengl", "glsl"})
_ATOMICS = frozenset(
    {"atomicAdd", "atomicMin", "atomicMax", "atomicExchange", "atomicCompSwap"}
)
_FLOATS = frozenset({"float", "double"})
_BLOCK = "glsl_buffer_block"
_READ_ONLY = "readonly"
_LAYOUT = "std430"


def declare_blocks_as_buffers(program, target) -> None:
    """Declare the std430 storage blocks of ``program`` as structured buffers when ``target`` has no other buffer."""
    target = str(target or "")
    float_atomics_only = target in _FLOAT_ATOMIC_TARGETS
    if not (float_atomics_only or target in TARGETS):
        return
    if not isinstance(program, A.ShaderNode):
        return
    structs = {struct.name: struct for struct in iter_structs(program)}
    blocks = {
        variable.name: (variable, structs[variable.var_type.name])
        for variable in getattr(program, "global_variables", None) or []
        if _is_std430_block(variable, structs)
    }
    if not blocks:
        return
    if float_atomics_only:
        for name in _declared_names(program):
            blocks.pop(name, None)
        blocks = _float_atomic_blocks(program, blocks, structs, target in _GLSL)
        if not blocks:
            return
    _make_names_unique(
        program,
        list(iter_functions(program)),
        [variable for variable, _struct in blocks.values()],
    )
    blocks = {entry[0].name: entry for entry in blocks.values()}
    parents = _parents(program)
    uses = {name: [] for name in blocks}
    for function in iter_functions(program):
        for node in _walk(function.body):
            if isinstance(node, A.IdentifierNode) and node.name in uses:
                uses[node.name].append(node)
    for name, (variable, struct) in blocks.items():
        if _ends_in_runtime_array(struct):
            _declare_elements(program, variable, struct, uses[name], parents)
        else:
            _declare_single_element(variable, struct, uses[name], parents)


def declare_array_blocks(program, variables) -> bool:
    """Declare each block of ``variables`` as the structured buffer of its runtime array, or change none of them."""
    structs = {struct.name: struct for struct in iter_structs(program)}
    if not all(_is_std430_block(variable, structs) for variable in variables):
        return False
    _make_names_unique(program, list(iter_functions(program)), list(variables))
    parents = _parents(program)
    names = {variable.name for variable in variables}
    uses = {name: [] for name in names}
    for function in iter_functions(program):
        for node in _walk(function.body):
            if isinstance(node, A.IdentifierNode) and node.name in names:
                uses[node.name].append(node)
    blocks = [(v, structs[v.var_type.name], uses[v.name]) for v in variables]
    for _variable, struct, accesses in blocks:
        member = struct.members[-1]
        if (
            len(struct.members) != 1
            or getattr(member, "attributes", None)
            or not _ends_in_runtime_array(struct)
            or any(_array_use(use, member.name, parents) is None for use in accesses)
        ):
            return False
    for variable, struct, accesses in blocks:
        _declare_elements(program, variable, struct, accesses, parents)
    return True


def _float_atomic_blocks(program, blocks, structs, any_member):
    """The blocks of one runtime array of floats that an atomic function of ``program`` changes an element of.

    With ``any_member``, also those without a runtime array, and those of one runtime array of structures, when the
    atomic function changes a float anywhere in them.
    """
    changed, members = set(), set()
    for function in iter_functions(program):
        for node in _walk(function.body):
            if not isinstance(node, A.FunctionCallNode) or not node.arguments:
                continue
            element = node.arguments[0]
            if call_name(node) not in _ATOMICS:
                continue
            if isinstance(element, A.ArrayAccessNode):
                owner = getattr(element.array_expr, "object_expr", None)
                changed.add(getattr(owner, "name", None))
            if any_member and _is_float_member(element, blocks, structs):
                members.add(_place(element)[0])
    return {
        name: (variable, struct)
        for name, (variable, struct) in blocks.items()
        if (name in changed and _is_float_array(struct))
        or (
            name in members
            and (len(struct.members) == 1 or not _ends_in_runtime_array(struct))
        )
    }


def _place(node):
    """The variable at the root of ``node`` and the members (or ``None`` for an index) that lead from it."""
    steps = []
    while True:
        if isinstance(node, A.MemberAccessNode):
            steps.append(node.member)
            node = node.object_expr
        elif isinstance(node, A.ArrayAccessNode):
            steps.append(None)
            node = node.array_expr
        else:
            return getattr(node, "name", None), steps[::-1]


def _is_float_member(node, blocks, structs):
    name, steps = _place(node)
    if name not in blocks:
        return False
    found = blocks[name][0].var_type
    for step in steps:
        if step is None:
            found = getattr(found, "element_type", None)
            continue
        struct = structs.get(getattr(found, "name", None))
        members = {member.name: member for member in getattr(struct, "members", [])}
        found = members[step].member_type if step in members else None
    return getattr(found, "name", None) in _FLOATS


def _is_float_array(struct):
    if len(struct.members) != 1 or not _ends_in_runtime_array(struct):
        return False
    element = struct.members[0].member_type.element_type
    return getattr(element, "name", None) in _FLOATS


def _is_std430_block(variable, structs):
    layouts = [
        [getattr(argument, "name", None) for argument in attribute.arguments or []]
        for attribute in getattr(variable, "attributes", None) or []
        if attribute.name == _BLOCK
    ]
    declared = getattr(variable, "var_type", None)
    return (
        layouts in ([[_LAYOUT]], [[]])  # std430 is the attribute's default.
        and isinstance(declared, A.NamedType)
        and not declared.generic_args
        and bool(getattr(structs.get(declared.name), "members", None))
    )


def _declare_single_element(variable, struct, uses, parents):
    _declare(variable, A.NamedType(struct.name))
    for use in uses:
        element = A.ArrayAccessNode(
            A.IdentifierNode(variable.name), A.LiteralNode(0, A.PrimitiveType("int"))
        )
        _replace(parents, use, element)


def _declare_elements(program, variable, struct, uses, parents):
    member = struct.members[-1]
    if len(struct.members) != 1 or getattr(member, "attributes", None):
        return
    accesses = [_array_use(use, member.name, parents) for use in uses]
    if None in accesses:
        return
    _declare(variable, clone(member.member_type.element_type))
    for node in accesses:
        buffer = A.IdentifierNode(variable.name)
        if isinstance(node, A.ArrayAccessNode):
            index = node.index_expr
            element = A.ArrayAccessNode(buffer, index)
            parents[id(index)] = (element, "index_expr", None)
        else:
            element = call("int", [call("buffer_dimensions", [buffer])])
        _replace(parents, node, element)
    StorageBlockNormalizer(program, "").drop_unused_struct(struct)


def _array_use(use, member, parents):
    """The ``v.a[i]`` or ``v.a.length()`` node around the use ``v``, or ``None`` for another use."""

    def parent(node):
        return parents.get(id(node), (None, None, None))[0]

    access = parent(use)
    if not (isinstance(access, A.MemberAccessNode) and access.member == member):
        return None
    owner = parent(access)
    if isinstance(owner, A.ArrayAccessNode) and owner.array_expr is access:
        return owner
    if isinstance(owner, A.MemberAccessNode) and owner.member == "length":
        invocation = parent(owner)
        if isinstance(invocation, A.FunctionCallNode) and not invocation.arguments:
            return invocation
    return None


def _declare(variable, element):
    """Make ``variable`` a structured buffer of ``element`` with std430's layout."""
    attributes = variable.attributes or []
    qualifiers = {str(q).lower() for q in getattr(variable, "qualifiers", None) or []}
    read_only = _READ_ONLY in qualifiers or any(
        attribute.name == _READ_ONLY for attribute in attributes
    )
    buffer = "StructuredBuffer" if read_only else "RWStructuredBuffer"
    variable.var_type = variable.vtype = A.NamedType(buffer, [element])
    variable.qualifiers = [
        q
        for q in getattr(variable, "qualifiers", None) or []
        if str(q).lower() not in ("buffer", _READ_ONLY)
    ]
    variable.attributes = [
        *(a for a in attributes if a.name not in (_BLOCK, _READ_ONLY)),
        A.AttributeNode("buffer_layout", [A.IdentifierNode(_LAYOUT)]),
    ]
