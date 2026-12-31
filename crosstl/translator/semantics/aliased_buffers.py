"""Storage buffers of one program that share a descriptor set and binding, as views of one memory.

Vulkan lets a shader declare several storage buffers at one set and binding, each with another element type: a load of
``b[i]`` as a ``vec4`` reads the bytes that ``a[4 * i]`` holds as a ``uint`` (Vulkan 1.3, section 15.5.4; SPIR-V 1.6,
section 2.18.2, ``Aliased``). Compute libraries read packed data that way:

.. code-block:: glsl

    layout(binding = 0) buffer A { uint a[]; };
    layout(binding = 0) buffer B { vec4 b[]; };

GLSL and SPIR-V output declare such buffers as they are, marked ``@aliased``. An HLSL register, a Metal buffer index
and a WGSL binding hold one resource, and the other targets receive one argument for each buffer, so there
:func:`share_aliased_buffers` keeps one buffer of the group and reads the others through a pointer to its elements:

.. code-block:: glsl

    a[4 * i + 1] = floatBitsToUint(((device vec4*)a)[i].x);

The pointer passes and generators write those pointers for each target. GLSL output does the same with a group that has
8- or 16-bit elements, which it would otherwise store in 32 bits each.

Only buffers that one entry point uses together are changed; one that no function reads is left out. A group that has another form than a runtime array of
elements is refused where the target cannot declare it: two registers would be two memories.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.hlsl_entry_arguments import entry_argument_owners
from ..diagnostics import CODE_PREFIX, TranslationDiagnostic
from .block_buffers import declare_array_blocks
from .device_private_globals import _make_names_unique
from .hub_types import _stages as program_stages
from .hub_types import (
    buffer_value_type,
    call_name,
    element_type_node,
    iter_functions,
    iter_structs,
)
from .memory_pointers import WORD_VIEWS
from .rewrite import clone
from .storage_blocks import (
    StorageBlockNormalizer,
    _literal_int,
    _parents,
    _replace,
    _walk,
    normalize_spirv_storage_blocks,
)

__all__ = [
    "ALIASED",
    "AliasedBuffersUnsupportedError",
    "aliased_memory",
    "is_aliased_buffer",
    "mark_aliased",
    "share_aliased_buffers",
]

ALIASED = "aliased"
_NATIVE = frozenset({"opengl", "glsl", "vulkan", "spirv"})
_BLOCK = "glsl_buffer_block"
_STRUCTURED = {"StructuredBuffer", "RWStructuredBuffer"}
# A program written in CrossGL for Direct3D may give ``t0`` and ``u0`` the same number: they are two bindings.
_REGISTER_SOURCES = frozenset({"", "cgl", "crossgl"})
# These languages have atomics on a pointer to another integer type than the buffer's.
_POINTER_ATOMICS = frozenset({"cuda", "hip", "metal"})
_LENGTHS = {"buffer_dimensions"}
_ATOMIC_PREFIXES = ("atomic", "Interlocked")


class AliasedBuffersUnsupportedError(TranslationDiagnostic):
    """Storage buffers at one binding that a target can neither declare nor read through one buffer."""

    def __init__(self, names, slot, target, detail):
        super().__init__(
            f"The storage buffers {names} share descriptor set {slot[0]} binding {slot[1]}, so they are one memory; "
            f"{target} output binds one buffer there and reads the others through it, which {detail}",
            target=target,
            code=f"{CODE_PREFIX}aliased-buffers-unsupported",
        )


def share_aliased_buffers(
    program, target, source=None, *, may_query_length=True
) -> int:
    """Make the storage buffers of ``program`` at one binding one memory for ``target``; returns how many changed."""
    if not isinstance(program, A.ShaderNode):
        return 0
    by_register = target == "directx" and source in _REGISTER_SOURCES
    if not _groups(program, by_register):
        return 0
    normalize_spirv_storage_blocks(
        program, source, target, may_query_length=may_query_length
    )
    changed = _drop_unused(program, _groups(program, by_register).values())
    for (*slot, _), group in _groups(program, by_register).items():
        together = _used_together(program, group)
        if len(together) < 2:
            continue
        changed += 1
        if target in _NATIVE and not any(_is_narrow(program, v) for v in together):
            for variable in together:
                mark_aliased(variable, together[0].name)
            continue
        _Views(program, target, slot, together).write()
        # HLSL and GLSL output write these pointers on the buffer's 32-bit words at once, instead of after a refusal.
        program.annotations[WORD_VIEWS] = True
    return changed


def is_aliased_buffer(node) -> bool:
    """Whether the storage buffer ``node`` shares its binding, and so its memory, with another buffer."""
    return aliased_memory(node) is not None


def aliased_memory(node):
    """The name of the memory that the aliased buffer ``node`` shows, or ``None`` for another buffer."""
    for attribute in getattr(node, "attributes", None) or []:
        if getattr(attribute, "name", None) == ALIASED:
            return attribute.arguments[0].name
    return None


def mark_aliased(node, memory):
    """Mark the buffer ``node`` as a view of ``memory``, the name of its first buffer."""
    argument = A.IdentifierNode(memory)
    node.attributes = [
        *(node.attributes or []),
        A.AttributeNode(ALIASED, [argument]),
    ]


def _attribute_integer(variable, name):
    for attribute in getattr(variable, "attributes", None) or []:
        if attribute.name == name and len(attribute.arguments or []) == 1:
            return _literal_int(attribute.arguments[0])
    return None


def _slot(variable):
    """The descriptor set and binding that the source gives ``variable``, or ``None``."""
    binding = _attribute_integer(variable, "binding")
    if binding is not None:
        return _attribute_integer(variable, "set") or 0, binding
    for attribute in getattr(variable, "attributes", None) or []:
        # HLSL's ``[[vk::binding(binding, set)]]``.
        if attribute.name == "vk_binding" and attribute.arguments:
            numbers = [_literal_int(argument) for argument in attribute.arguments]
            if None not in numbers:
                return (numbers[1] if len(numbers) > 1 else 0), numbers[0]
    return None


def _is_storage_buffer(variable):
    declared = getattr(variable, "var_type", None)
    if not isinstance(declared, A.NamedType):
        return False
    if declared.name in _STRUCTURED:
        return True
    return any(a.name == _BLOCK for a in getattr(variable, "attributes", None) or [])


def _groups(program, by_register):
    """The storage buffers that the source binds at one descriptor set and binding, by that slot.

    ``by_register`` tells the read-only buffers, in ``t`` registers, from the written ones, in ``u`` registers.
    """
    slots = {}
    for variable in getattr(program, "global_variables", None) or []:
        if not isinstance(variable, A.VariableNode) or not _is_storage_buffer(variable):
            continue
        slot = _slot(variable)
        if slot is not None:
            read_only = by_register and variable.var_type.name == "StructuredBuffer"
            slots.setdefault((*slot, read_only), []).append(variable)
    return {slot: group for slot, group in slots.items() if len(group) > 1}


def _drop_unused(program, groups):
    """Leave out the buffers of ``groups`` that no function reads: another one describes the binding."""
    read = {
        node.name
        for function in iter_functions(program)
        for node in _walk(function.body)
        if isinstance(node, A.IdentifierNode)
    }
    dropped = set()
    for group in groups:
        unused = [variable for variable in group if variable.name not in read]
        if len(unused) == len(group):
            del unused[0]
        dropped.update(id(variable) for variable in unused)
    program.global_variables = [
        variable for variable in program.global_variables if id(variable) not in dropped
    ]
    structs = {struct.name: struct for struct in iter_structs(program)}
    for variable in [variable for group in groups for variable in group]:
        struct = structs.get(variable.var_type.name)
        if id(variable) in dropped and struct is not None:
            StorageBlockNormalizer(program, "").drop_unused_struct(struct)
    return len(dropped)


def _may_share_entry(group):
    """Can any entry bind two buffers in this group, before looking at the functions it calls?"""
    seen = set()
    for variable in group:
        owners = entry_argument_owners(variable)
        if not owners or not seen.isdisjoint(owners):
            return True  # A module buffer is visible to all entries.
        seen.update(owners)
    return False


def _used_together(program, group):
    """The buffers of ``group`` that an entry point uses with another one of them.

    A buffer that is an argument of one kernel is not the buffer of that name that another kernel uses.
    """
    if not _may_share_entry(group):
        return []
    names = {variable.name for variable in group}
    bodies = {}
    for function in iter_functions(program):
        bodies.setdefault(function.name, []).append(function.body)
    uses, calls = {}, {}
    for name, body in bodies.items():
        nodes = list(_walk(body))
        uses[name] = {
            node.name
            for node in nodes
            if isinstance(node, A.IdentifierNode) and node.name in names
        }
        calls[name] = {
            call_name(node) for node in nodes if isinstance(node, A.FunctionCallNode)
        }
    together = []
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        if entry is None:
            continue
        pending, reached, used = [entry.name], set(), set()
        while pending:
            name = pending.pop()
            if name in reached or name not in bodies:
                continue
            reached.add(name)
            used |= uses[name]
            pending.extend(calls[name])
        found = [
            variable
            for variable in group
            if variable.name in used
            and entry.name in (entry_argument_owners(variable) or (entry.name,))
        ]
        if len(found) > 1:
            together += found
    return [variable for variable in group if any(variable is v for v in together)]


def _is_narrow(program, variable):
    """Whether ``variable`` holds 8- or 16-bit numbers."""
    structs = {
        struct.name: struct for struct in getattr(program, "structs", None) or []
    }
    pending, seen = [variable.var_type], set()
    while pending:
        declared = pending.pop()
        element = element_type_node(declared)
        if element is not None:
            pending.append(element)
            continue
        value = buffer_value_type(declared)
        if value is not None:
            if value.kind != "b" and value.bits < 32:
                return True
            continue
        name = getattr(declared, "name", None)
        if name in structs and name not in seen:
            seen.add(name)
            pending.extend(m.member_type for m in structs[name].members or [])
    return False


class _Views:
    """One group of buffers, written as one buffer and pointers to it."""

    def __init__(self, program, target, slot, group):
        self.program, self.target, self.slot, self.group = program, target, slot, group
        self.names = ", ".join(f"'{variable.name}'" for variable in group)

    def refuse(self, detail):
        raise AliasedBuffersUnsupportedError(self.names, self.slot, self.target, detail)

    def write(self):
        if not declare_array_blocks(
            self.program, [v for v in self.group if v.var_type.name not in _STRUCTURED]
        ):
            self.refuse("needs blocks of one runtime array")
        _make_names_unique(self.program, list(iter_functions(self.program)), self.group)
        self.parents = _parents(self.program)
        uses = {variable.name: [] for variable in self.group}
        for function in iter_functions(self.program):
            for node in _walk(function.body):
                if isinstance(node, A.IdentifierNode) and node.name in uses:
                    uses[node.name].append(node)
                elif isinstance(node, A.FunctionCallNode):
                    self.index_load(node, uses)
        elements = {v.name: element_type_node(v.var_type) for v in self.group}
        self.read_only = all(v.var_type.name == "StructuredBuffer" for v in self.group)
        owner = self.choose_owner(uses, elements)
        element = elements[owner.name]
        if not _is_word(element):
            element = A.PrimitiveType("uint")
        for variable in self.group:
            if variable is owner and element is elements[owner.name]:
                continue
            for use in uses[variable.name]:
                self.point(use, owner.name, element, elements[variable.name])
        owner.var_type = owner.vtype = A.NamedType(
            "StructuredBuffer" if self.read_only else "RWStructuredBuffer", [element]
        )
        self.share_qualifiers(owner)
        dropped = {id(variable) for variable in self.group if variable is not owner}
        self.program.global_variables = [
            v for v in self.program.global_variables if id(v) not in dropped
        ]

    def index_load(self, node, names):
        """Write ``buffer_load(v, i)`` of a buffer in ``names`` as ``v[i]``."""
        arguments = node.arguments or []
        if call_name(node) != "buffer_load" or len(arguments) != 2:
            return
        buffer, index = arguments
        if getattr(buffer, "name", None) not in names:
            return
        element = A.ArrayAccessNode(buffer, index)
        _replace(self.parents, node, element)
        self.parents[id(buffer)] = (element, "array_expr", None)
        self.parents[id(index)] = (element, "index_expr", None)

    def choose_owner(self, uses, elements):
        """The buffer that stays: the one atomics change, else one of 32-bit numbers, else the first."""
        changed = [
            v for v in self.group if any(self.is_atomic(use) for use in uses[v.name])
        ]
        if changed and self.target in _POINTER_ATOMICS:
            return changed[0]
        if len({repr(elements[v.name]) for v in changed}) > 1:
            self.refuse("cannot give atomics of two element types")
        if changed:
            if not _is_word(elements[changed[0].name]):
                self.refuse(
                    "cannot give atomics of elements that are not 32-bit integers"
                )
            return changed[0]
        words = [v for v in self.group if _is_word(elements[v.name])]
        return (words or self.group)[0]

    def parent(self, node):
        return self.parents.get(id(node), (None, None, None))[0]

    def is_atomic(self, use):
        access = self.parent(use)
        owner = self.parent(access)
        return (
            isinstance(owner, A.FunctionCallNode)
            and call_name(owner).startswith(_ATOMIC_PREFIXES)
            and bool(owner.arguments)
            and owner.arguments[0] is access
        )

    def point(self, use, owner, element, viewed):
        """Read ``use`` through a pointer to ``viewed`` elements in the buffer ``owner``."""
        access = self.parent(use)
        if isinstance(access, A.ArrayAccessNode) and access.array_expr is use:
            pointee, swizzle = viewed, None
            value = buffer_value_type(viewed)
            if value is not None and value.lanes == 3:
                # std430 puts the elements of an array of three-component vectors 16 bytes apart.
                pointee = A.VectorType(clone(viewed.element_type), 4)
                swizzle = "xyz"
            pointer = A.PointerType(
                clone(pointee),
                is_mutable=not self.read_only,
                address_space="device",
            )
            index = access.index_expr
            view = A.ArrayAccessNode(
                A.PointerReinterpretNode(A.IdentifierNode(owner), pointer), index
            )
            around = self.parent(access)
            if swizzle and not isinstance(
                around, (A.MemberAccessNode, A.ArrayAccessNode)
            ):
                view = A.MemberAccessNode(view, swizzle)
            _replace(self.parents, access, view)
            self.parents[id(index)] = (view, "index_expr", None)
            return
        if isinstance(access, A.FunctionCallNode) and call_name(access) in _LENGTHS:
            held, taken = _size(element), _size(viewed)
            if not (held and taken):
                self.refuse("cannot count elements that are structures")
            use.name = owner
            if held != taken:
                around = self.parents[id(access)]
                count = A.BinaryOpNode(
                    A.BinaryOpNode(access, "*", _uint(held)), "/", _uint(taken)
                )
                _replace(self.parents, access, count)
                self.parents[id(access)] = (count.left, "left", None)
                self.parents[id(count)] = around
            return
        self.refuse("cannot follow a buffer that is passed as a value")

    def share_qualifiers(self, owner):
        """Give ``owner`` the memory qualifiers that any buffer of the group has."""
        names = {a.name for a in owner.attributes or []}
        qualifiers = list(getattr(owner, "qualifiers", None) or [])
        for variable in self.group:
            for qualifier in ("coherent", "volatile", "globallycoherent"):
                if qualifier in (getattr(variable, "qualifiers", None) or []):
                    if qualifier not in qualifiers:
                        qualifiers.append(qualifier)
                for attribute in variable.attributes or []:
                    if attribute.name == qualifier and qualifier not in names:
                        names.add(qualifier)
                        owner.attributes = [*owner.attributes, clone(attribute)]
        owner.qualifiers = [
            q for q in qualifiers if q not in ("readonly", "writeonly", "restrict")
        ]
        owner.attributes = [
            a
            for a in owner.attributes or []
            if a.name not in ("readonly", "writeonly", "restrict")
        ]


def _uint(value):
    return A.LiteralNode(value, A.PrimitiveType("uint"))


def _is_word(element):
    value = buffer_value_type(element)
    return (
        value is not None
        and value.kind in "iu"
        and value.bits == 32
        and value.lanes == 1
    )


def _size(element):
    """Bytes from one element of a std430 array to the next, or ``None`` for a structure or matrix."""
    value = buffer_value_type(element)
    if value is None or value.kind == "b":
        return None
    return value.bits // 8 * (4 if value.lanes == 3 else value.lanes)
